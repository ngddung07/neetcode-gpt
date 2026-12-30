import os
import re
import subprocess

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import GPT
from .grouped_query_attention import GQAGPT

# Pretrained Drake-lyrics GPT from the course (weights only; vocab is data/vocab.py's DRAKE_INT_TO_CHAR)
REPO_URL = "https://github.com/gptandchill/drake-lyric-generator"
REPO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "drake-lyric-generator")

# Hyperparameters, read off the tensor shapes in weights.pt
DRAKE_HPARAMS = dict(
    vocab_size=104,      # token_embedding.weight: (104, 252)
    context_length=128,  # pos_embedding.weight:   (128, 252)
    model_dim=252,       # embedding width
    num_blocks=6,        # transformer_blocks.0 .. 5
    num_heads=6,         # attention_heads.0 .. 5 (head size 42 = 252 / 6)
)

# Default song plan for generate.py's Solution.generate_song: (section header, characters to generate).
# A header that appears again (the chorus) reuses its first text word for word.
DRAKE_SONG_STRUCTURE = [
    ("[Intro]", 120),
    ("[Verse 1: Drake]", 400),
    ("[Chorus: Drake]", 250),
    ("[Verse 2: Drake]", 400),
    ("[Chorus: Drake]", 250),
    ("[Outro]", 120),
]

# weights.pt names -> model/gpt.py attribute names
KEY_RENAMES = [
    (r"^token_embedding\.", "word_embed."),
    (r"^pos_embedding\.", "pos_embed."),
    (r"^layer_norm_three\.", "layer_norm."),
    (r"^vocab_projection\.", "vocab_proj."),
    (r"^transformer_blocks\.", "transformer."),
    (r"\.mhsa\.attention_heads\.", ".attention.att_heads."),
    (r"\.query_layer\.", ".query_gen."),
    (r"\.key_layer\.", ".key_gen."),
    (r"\.value_layer\.", ".value_gen."),
    (r"\.mhsa\.compute\.", ".attention.output_proj."),
    (r"\.layer_norm_one\.", ".first_norm."),
    (r"\.layer_norm_two\.", ".second_norm."),
    (r"\.vanilla_nn\.first_linear_layer\.", ".linear_network.up_projection."),
    (r"\.vanilla_nn\.second_linear_layer\.", ".linear_network.down_projection."),
]


def rename(key: str) -> str:
    """weights.pt name -> model/gpt.py attribute name."""
    for pattern, replacement in KEY_RENAMES:
        key = re.sub(pattern, replacement, key)
    return key


def load_pretrained_state() -> dict:
    """git clone the weights repo once, then load weights.pt (raw names, on CPU)."""
    if not os.path.isdir(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    return torch.load(os.path.join(REPO_DIR, "weights.pt"), map_location="cpu", weights_only=True)


def load_drake_gpt(device: torch.device) -> GPT:
    """model/gpt.py's GPT with the pretrained weights loaded, in eval mode."""
    model = GPT(**DRAKE_HPARAMS)
    # The pretrained output projection in each attention layer has a bias, but
    # gpt.py's (do-not-modify) MultiHeadedSelfAttention builds it with bias=False.
    for block in model.transformer:
        block.attention.output_proj = nn.Linear(DRAKE_HPARAMS["model_dim"], DRAKE_HPARAMS["model_dim"], bias=True)
    state = {rename(k): v for k, v in load_pretrained_state().items()}
    model.load_state_dict(state, strict=True)  # strict: fails loudly if any name/shape mismatches
    return model.to(device).eval()  # eval: turn off dropout for generation


def mha_to_gqa_state(raw: dict, num_kv_heads: int) -> dict:
    """Map weights.pt onto GQAGPT, mean-pooling each group of K/V heads into one shared head
    (the GQA paper's conversion, Ainslie et al. 2023)."""
    H, L = DRAKE_HPARAMS["num_heads"], DRAKE_HPARAMS["num_blocks"]
    state = {rename(k): v for k, v in raw.items() if ".attention_heads." not in k}  # same renames, except per-head weights
    groups = H // num_kv_heads
    for b in range(L):
        head = lambda h, kind: raw[f"transformer_blocks.{b}.mhsa.attention_heads.{h}.{kind}_layer.weight"]
        state[f"transformer.{b}.attention.q_proj.weight"] = torch.cat([head(h, "query") for h in range(H)])
        for kind, name in (("key", "k_proj"), ("value", "v_proj")):
            state[f"transformer.{b}.attention.{name}.weight"] = torch.cat([
                torch.stack([head(h, kind) for h in range(j * groups, (j + 1) * groups)]).mean(0)
                for j in range(num_kv_heads)
            ])
    return state


def load_drake_gqa(device: torch.device, num_kv_heads: int, context_length: int = DRAKE_HPARAMS["context_length"]) -> GQAGPT:
    """GQAGPT initialised from the pretrained weights (K/V heads mean-pooled), in eval mode.
    A context_length other than the pretrained 128 stretches the 128 learned position embeddings
    over the new length by linear interpolation (position interpolation); uptrain it afterwards."""
    state = mha_to_gqa_state(load_pretrained_state(), num_kv_heads)
    pos = state["pos_embed.weight"]  # (128, model_dim)
    if context_length != pos.shape[0]:
        state["pos_embed.weight"] = F.interpolate(pos.T[None], size=context_length, mode="linear", align_corners=True)[0].T
    model = GQAGPT(**{**DRAKE_HPARAMS, "context_length": context_length}, num_kv_heads=num_kv_heads)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
