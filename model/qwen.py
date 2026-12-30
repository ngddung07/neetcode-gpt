"""Qwen2.5 built on this repo's GQAGPT, with the official pretrained weights.

GQAGPT -> Qwen2.5 takes three changes, each marked CHANGE below:
  1. learned position embeddings -> RoPE inside every attention layer
  2. LayerNorm                   -> RMSNorm
  3. ReLU feed-forward           -> SwiGLU
The blocks, skip connections, grouped-query attention and KVCache are reused.
"""
import hashlib
import json
import os
import urllib.request
from typing import Iterator, List, Optional

import torch
import torch.nn as nn

from .grouped_query_attention import GQAGPT, GQATransformerBlock, GroupedQueryAttention
from .kv_cache import KVCache

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qwen-weights")

# name -> (pinned Hugging Face revision, {weights file: sha256}); larger models are split over several files
QWEN_MODELS = {
    "Qwen2.5-0.5B-Instruct": ("7ae557604adf67be50417f59c2c2f167def9a775", {
        "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"}),
    "Qwen2.5-3B-Instruct": ("aa8e72537993ba99e69dfaafa59ed015b17504d1", {  # research license: non-commercial use only
        "model-00001-of-00002.safetensors": "67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
        "model-00002-of-00002.safetensors": "a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d"}),
}


def apply_rope(x: torch.Tensor, start: int, base: float) -> torch.Tensor:
    """CHANGE 1. Rotate each pair (x[i], x[i + d/2]) by position * base^(-2i/d).
    x: (batch, seq_len, heads, head_dim); start: position of the first token (> 0 with a cache)."""
    T, half = x.shape[1], x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = torch.arange(start, start + T, device=x.device, dtype=torch.float32)[:, None] * freqs  # (seq_len, half)
    cos, sin = angles.cos()[:, None].to(x.dtype), angles.sin()[:, None].to(x.dtype)  # (seq_len, 1, half): same for all heads
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class RMSNorm(nn.Module):
    """CHANGE 2. rms_normalization.py's formula as a layer: no mean subtraction, no bias."""

    def __init__(self, model_dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(model_dim))  # gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()  # squares can overflow or lose precision in 16-bit
        return self.weight * (x32 / torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class SwiGLU(nn.Module):
    """CHANGE 3. down(SiLU(gate(x)) * up(x)): the gate decides how much of each feature passes."""

    def __init__(self, model_dim: int, hidden_dim: int):
        super().__init__()
        self.gate_projection = nn.Linear(model_dim, hidden_dim, bias=False)
        self.up_projection = nn.Linear(model_dim, hidden_dim, bias=False)
        self.down_projection = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_projection(nn.functional.silu(self.gate_projection(x)) * self.up_projection(x))


class QwenAttention(GroupedQueryAttention):
    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int, rope_base: float):
        super().__init__(model_dim, num_heads, num_kv_heads)
        self.rope_base = rope_base
        # Qwen2.5 has a bias on Q, K and V, and none on the output
        self.q_proj = nn.Linear(model_dim, num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=True)

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> torch.Tensor:
        # Same steps as GroupedQueryAttention.forward; the two RoPE lines are new
        Q = self.q_proj(x).unflatten(-1, (self.num_heads, self.head_dim))
        K = self.k_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim))
        V = self.v_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim))
        start = 0 if kv_cache is None or kv_cache.cache_k is None else kv_cache.cache_k.shape[1]
        Q = apply_rope(Q, start, self.rope_base)
        K = apply_rope(K, start, self.rope_base)  # before the cache: cached keys are already rotated
        if kv_cache is not None:
            K, V = kv_cache.update(K, V)
        Q, K, V = Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)
        num_groups = self.num_heads // self.num_kv_heads
        K = torch.repeat_interleave(K, num_groups, dim=1)
        V = torch.repeat_interleave(V, num_groups, dim=1)
        att_weights = Q @ K.transpose(-2, -1) / self.head_dim ** 0.5
        mask = torch.tril(torch.ones(Q.shape[2], K.shape[2], dtype=torch.bool, device=x.device), diagonal=start)
        att_weights = att_weights.masked_fill(~mask, float("-inf"))
        scores = torch.softmax(att_weights.float(), dim=-1).to(V.dtype) @ V  # softmax in 32-bit
        return self.output_proj(scores.transpose(1, 2).flatten(start_dim=2))


class QwenTransformerBlock(GQATransformerBlock):  # forward (two skip connections) is inherited unchanged
    def __init__(self, cfg: dict):
        dim = cfg["hidden_size"]
        super().__init__(dim, cfg["num_attention_heads"], cfg["num_key_value_heads"])
        self.attention = QwenAttention(dim, cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["rope_theta"])
        self.linear_network = SwiGLU(dim, cfg["intermediate_size"])
        self.first_norm = RMSNorm(dim, cfg["rms_norm_eps"])
        self.second_norm = RMSNorm(dim, cfg["rms_norm_eps"])


class QwenGPT(GQAGPT):  # new_cache is inherited
    def __init__(self, cfg: dict):
        dim = cfg["hidden_size"]
        super().__init__(cfg["vocab_size"], 1, dim, 0, cfg["num_attention_heads"], cfg["num_key_value_heads"])
        del self.pos_embed  # RoPE replaces it
        self.transformer = nn.ModuleList([QwenTransformerBlock(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.layer_norm = RMSNorm(dim, cfg["rms_norm_eps"])
        self.vocab_proj = nn.Linear(dim, cfg["vocab_size"], bias=False)
        self.context_length = cfg["max_position_embeddings"]

    def forward(self, context: torch.Tensor, kv_caches: Optional[list] = None) -> torch.Tensor:
        x = self.word_embed(context)  # no position embedding added here
        for i, block in enumerate(self.transformer):
            x = block(x, None if kv_caches is None else kv_caches[i])
        return self.vocab_proj(self.layer_norm(x))


# Hugging Face names -> this repo's attribute names
QWEN_RENAMES = [
    ("model.embed_tokens.", "word_embed."),
    ("model.layers.", "transformer."),
    ("model.norm.", "layer_norm."),
    ("lm_head.", "vocab_proj."),
    (".self_attn.o_proj.", ".attention.output_proj."),
    (".self_attn.", ".attention."),
    (".mlp.gate_proj.", ".linear_network.gate_projection."),
    (".mlp.up_proj.", ".linear_network.up_projection."),
    (".mlp.down_proj.", ".linear_network.down_projection."),
    (".input_layernorm.", ".first_norm."),
    (".post_attention_layernorm.", ".second_norm."),
]


def rename_qwen(key: str) -> str:
    for old, new in QWEN_RENAMES:
        key = key.replace(old, new)
    return key


def download_qwen(name: str) -> str:
    """Fetch the official files once, check the weights' sha256, and return their folder."""
    revision, weights = QWEN_MODELS[name]
    folder = os.path.join(WEIGHTS_DIR, name)
    os.makedirs(folder, exist_ok=True)
    for file in ("config.json", "tokenizer.json", *weights):
        path = os.path.join(folder, file)
        if os.path.exists(path):
            continue
        print(f"downloading {name}/{file} ...")
        urllib.request.urlretrieve(f"https://huggingface.co/Qwen/{name}/resolve/{revision}/{file}", path + ".part")
        if file in weights:
            with open(path + ".part", "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != weights[file]:
                    raise ValueError(f"{path}.part does not match the published sha256")
        os.replace(path + ".part", path)
    return folder


def load_qwen(device: torch.device, name: str = "Qwen2.5-0.5B-Instruct", dtype: Optional[torch.dtype] = None):
    """Return (QwenGPT with the pretrained weights in eval mode, tokenizer).
    A model larger than the GPU still loads if the driver can spill into shared memory (it does on Windows/WSL),
    but the spilled part is about 12 times slower to read."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    folder = download_qwen(name)
    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    if dtype is None:  # the weights are published in bfloat16; most CPUs are faster in float32
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    state = {}
    for file in QWEN_MODELS[name][1]:  # one file at a time straight to the device, so RAM never holds the whole model
        for key, value in load_file(os.path.join(folder, file)).items():
            state[rename_qwen(key)] = value.to(device=device, dtype=dtype)
    if cfg["tie_word_embeddings"]:  # the small models reuse the embedding matrix as the output layer
        state["vocab_proj.weight"] = state["word_embed.weight"]
    with torch.device("meta"):  # build the shapes only; the real tensors come from state
        model = QwenGPT(cfg)
    model.load_state_dict(state, strict=True, assign=True)  # strict: fails loudly if any name/shape mismatches
    if cfg["tie_word_embeddings"]:
        model.vocab_proj.weight = model.word_embed.weight  # one matrix, not two copies
    model.requires_grad_(False)
    return model.eval(), Tokenizer.from_file(os.path.join(folder, "tokenizer.json")).compile()


SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def chat_prompt(message: str, first: bool = True) -> str:
    """Qwen's chat format. Later turns only add the new user message."""
    start = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n" if first else "\n"
    return f"{start}<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"


@torch.no_grad()
def generate_qwen(model: QwenGPT, tokens: List[int], kv_caches: list, stop: int, max_new_tokens: int = 512,
                  temperature: float = 0.7, top_p: float = 0.8, seed: int = 0) -> Iterator[int]:
    """Yield new tokens until `stop`. kv_caches keeps the conversation, so the next turn passes only its new tokens."""
    device = model.word_embed.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    context = torch.tensor([tokens], device=device)
    for _ in range(max_new_tokens):
        logits = model(context, kv_caches)[0, -1].float()
        if temperature == 0:
            token = int(logits.argmax())
        else:
            probs, order = torch.softmax(logits / temperature, dim=-1).sort(descending=True)
            probs[probs.cumsum(0) - probs >= top_p] = 0  # top-p: keep the smallest set that reaches top_p
            token = int(order[torch.multinomial(probs, 1, generator=generator)])
        context = torch.tensor([[token]], device=device)  # only the new token; the rest comes from the cache
        if token == stop:
            model(context, kv_caches)  # record the stop token, so the next turn continues correctly
            return
        yield token
    model(torch.tensor([[token, stop]], device=device), kv_caches)  # cut off at the limit: close the turn anyway
