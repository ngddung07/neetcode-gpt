import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import Optional  # for the optional kv_cache argument
from .kv_cache import KVCache  # cache class for forward(kv_cache=...)
from .gpt import GPT  # GQAGPT below extends gpt.py's GPT

class GroupedQueryAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        torch.manual_seed(0)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads

        self.q_proj = nn.Linear(model_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(num_heads * self.head_dim, model_dim, bias=False)
        self.round_output = True  # set False when training: torch.round zeroes gradients

    def forward(self, x: TensorType[float], kv_cache: Optional[KVCache] = None) -> TensorType[float]:  # optional cache (model/kv_cache.py)
        # 1. Project x into Q, K, V using the projection layers
        # 2. Reshape into heads: Q has num_heads, K and V have num_kv_heads
        Q = self.q_proj(x).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        K = self.k_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim))  # transpose moved below the cache
        V = self.v_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim))  # transpose moved below the cache
        if kv_cache is not None:  # KVCache appends along dim 1 (sequence), storing only the num_kv_heads heads
            K, V = kv_cache.update(K, V)  # K, V now cover cached + new positions
        K, V = K.transpose(1, 2), V.transpose(1, 2)  # the transpose(1, 2) from the lines above
        # 3. Expand K, V by repeating each KV head (num_heads // num_kv_heads) times
        num_groups = self.num_heads // self.num_kv_heads
        K = torch.repeat_interleave(K, num_groups, dim=1)
        V = torch.repeat_interleave(V, num_groups, dim=1)
        # 4. Compute scaled dot-product attention with causal mask
        att_weights = Q @ K.transpose(-2, -1) / (self.head_dim) ** (1/2)
        mask = torch.tril(torch.ones_like(att_weights, dtype = torch.bool), diagonal = K.shape[2] - Q.shape[2])  # offset by cached positions (0 without a cache)
        att_weights = att_weights.masked_fill(~mask, float('-inf'))
        scores = torch.softmax(att_weights, dim=-1) @ V
        # 5. Concatenate heads and apply output projection
        scores = scores.transpose(1, 2)
        output = self.output_proj(scores.flatten(start_dim=2))
        # 6. Return rounded output (decimals=4)
        return torch.round(output, decimals=4) if self.round_output else output  # unrounded when round_output is False


# ---- gpt.py's TransformerBlock and GPT with GroupedQueryAttention + an optional KV cache ----
# Lines that differ from the gpt.py originals are marked with a comment.
class GQATransformerBlock(GPT.TransformerBlock):
    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__(model_dim, num_heads)
        self.attention = GroupedQueryAttention(model_dim, num_heads, num_kv_heads)  # GQA replaces multi-head attention
        self.attention.output_proj = nn.Linear(model_dim, model_dim, bias=True)  # biased, like the pretrained weights
        self.attention.round_output = False  # trainable: no torch.round inside the model

    def forward(self, embedded: TensorType[float], kv_cache: Optional[KVCache] = None) -> TensorType[float]:  # + optional KV cache
        torch.manual_seed(0)
        embedded = embedded + self.attention(self.first_norm(embedded), kv_cache) # skip connection; passes the cache
        embedded = embedded + self.linear_network(self.second_norm(embedded)) # another skip connection
        return embedded


class GQAGPT(GPT):
    def __init__(self, vocab_size: int, context_length: int, model_dim: int, num_blocks: int, num_heads: int, num_kv_heads: int):
        super().__init__(vocab_size, context_length, model_dim, num_blocks, num_heads)
        self.transformer = nn.ModuleList([GQATransformerBlock(model_dim, num_heads, num_kv_heads) for _ in range(num_blocks)])  # ModuleList: Sequential can't pass caches

    def new_cache(self) -> list:  # new: one empty KVCache per block
        return [KVCache() for _ in self.transformer]

    def forward(self, context: TensorType[int], kv_caches: Optional[list] = None) -> TensorType[float]:  # + optional caches
        torch.manual_seed(0)
        # 1. Add token embeddings + position embeddings (use torch.arange for positions)
        word_embed = self.word_embed(context)
        B, T = context.shape
        start = 0 if kv_caches is None or kv_caches[0].cache_k is None else kv_caches[0].cache_k.shape[1]  # number of cached tokens
        pos_embed = self.pos_embed(torch.arange(start, start + T, device=context.device))  # positions continue after the cache
        x = word_embed + pos_embed
        # 2. Pass through transformer blocks
        for i, block in enumerate(self.transformer):  # loop instead of Sequential, giving each block its cache
            x = block(x, None if kv_caches is None else kv_caches[i])  # was: x = self.transformer(x)
        # 3. Apply final LayerNorm, then project to vocab_size
        x = self.layer_norm(x)
        x = self.vocab_proj(x)
        # 4. Return logits (no softmax)
        return x
