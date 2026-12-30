import torch
import torch.nn as nn
import math
from typing import List
import numpy as np


class WeightInit:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        return torch.round(torch.randn((fan_out, fan_in)) * (2/(fan_in + fan_out)) ** (1/2), decimals = 4).tolist()

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        return torch.round(torch.randn((fan_out, fan_in)) * (2/fan_in) ** (1/2), decimals = 4).tolist()

    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        torch.manual_seed(0)
        
        match init_type:
            # Xavier initialization
            case 'xavier':
                input_std = math.sqrt(2 / (input_dim + hidden_dim))
                hidden_std = math.sqrt(1 / (hidden_dim))
            # Kaiming initialization
            case 'kaiming':
                input_std = math.sqrt(2 / (input_dim))
                hidden_std = math.sqrt(2 / (hidden_dim))
            # Random initialization
            case 'random':
                input_std, hidden_std = 1, 1
            case _:
                raise ValueError(f"Unknown init_type: {init_type!r} (expected 'xavier', 'kaiming' or 'random')")

        # Weight matrices generation (a list, since the first matrix has a different shape)
        weights = [torch.randn(hidden_dim, input_dim) * input_std] + [torch.randn(hidden_dim, hidden_dim) * hidden_std for _ in range(num_layers - 1)]

        # Draw input x
        x = torch.randn(1, input_dim)
        # std record for each layer
        std_output = []
        # Compute x = torch.relu(x @ W.T) for each layer
        for i in range(num_layers):
            x = torch.relu(x @ weights[i].T)
            std_output.append(round(x.std().item(), 2))
        
        return std_output




