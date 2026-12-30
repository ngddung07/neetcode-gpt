import torch
import torch.nn as nn
from typing import Tuple, Optional

class KVCache:
    def __init__(self):
        self.cache_k: Optional[torch.Tensor] = None  # (batch, seq_len, model_dim)
        self.cache_v: Optional[torch.Tensor] = None

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cache_k is None:
            # On the first call, initialize the cache with the given tensors.
            self.cache_k = new_k
            self.cache_v = new_v
        else:
            # Append new_k and new_v to the cache along the sequence dimension (dim=1).
            self.cache_k = torch.cat((self.cache_k, new_k), dim=1)
            self.cache_v = torch.cat((self.cache_v, new_v), dim=1)
        # Return the full (cached) K and V tensors.
        return (self.cache_k, self.cache_v)

    def clear(self):
        self.cache_k = None
        self.cache_v = None

class CachedAttention(nn.Module):
    def __init__(self, model_dim: int):
        super().__init__()
        torch.manual_seed(0)
        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> Tuple[torch.Tensor, KVCache]:
        # 1. Project x into Q, K, V using the linear layers
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        # 2. If kv_cache is None, create a new KVCache
        if kv_cache is None:
            kv_cache = KVCache()
        # 3. Update the cache with the new K and V
        cached_k, cached_v = kv_cache.update(K, V)
        # 4. Compute scaled dot-product attention using Q and the full cached K, V
        att_scores = Q @ (cached_k.transpose(1, 2)) / (Q.shape[2]) ** (1/2)
        # 5. Apply a causal mask offset by the number of previously cached tokens
        mask = torch.tril(torch.ones_like(att_scores), diagonal = cached_k.shape[1] - K.shape[1])
        att_scores = att_scores.masked_fill(mask == 0, float('-inf'))
        # 6. Return (rounded output, kv_cache)
        scores = torch.softmax(att_scores, dim=2)
        return (torch.round(scores @ cached_v, decimals=4), kv_cache)


@torch.no_grad()
def generate_cached(model, new_chars: int, context: torch.Tensor, context_length: int, int_to_char: dict, seed: int = 0) -> str:  # + optional sampling seed
    # generate.py's Solution.generate for a model with new_cache() (e.g. GQAGPT); differences are commented
    generator = torch.Generator(device=context.device).manual_seed(seed)
    gen_context = context
    token_to_char = []
    kv_caches = model.new_cache()  # one KVCache per block
    logits = model(gen_context[:, -context_length:], kv_caches)  # prefill: run the prompt once, filling the caches
    for i in range(new_chars):
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        sample = torch.multinomial(probs, 1, generator=generator)
        gen_context = torch.cat((gen_context, sample), dim=-1)
        token_to_char.append(int_to_char[int(sample)])
        if kv_caches[0].cache_k.shape[1] >= context_length:  # cache full: position embeddings stop at context_length
            kv_caches = model.new_cache()  # so restart the cache...
            logits = model(gen_context[:, -(context_length // 2):], kv_caches)  # ...from the last half-window
        else:
            logits = model(sample, kv_caches)  # only the new token; earlier K/V come from the cache
    return "".join(token_to_char)
