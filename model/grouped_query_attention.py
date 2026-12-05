import torch
import torch.nn as nn
from torchtyping import TensorType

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

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        # 1. Project x into Q, K, V using the projection layers
        # 2. Reshape into heads: Q has num_heads, K and V have num_kv_heads
        Q = self.q_proj(x).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        K = self.k_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        V = self.v_proj(x).unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        # 3. Expand K, V by repeating each KV head (num_heads // num_kv_heads) times
        num_groups = self.num_heads // self.num_kv_heads
        K = torch.repeat_interleave(K, num_groups, dim=1)
        V = torch.repeat_interleave(V, num_groups, dim=1)
        # 4. Compute scaled dot-product attention with causal mask
        att_weights = Q @ K.transpose(-2, -1) / (self.head_dim) ** (1/2)
        mask = torch.tril(torch.ones_like(att_weights, dtype = torch.bool))
        att_weights = att_weights.masked_fill(~mask, float('-inf'))
        scores = torch.softmax(att_weights, dim=-1) @ V
        # 5. Concatenate heads and apply output projection
        scores = scores.transpose(1, 2)
        output = self.output_proj(scores.flatten(start_dim=2))
        # 6. Return rounded output (decimals=4)
        return torch.round(output, decimals=4)
