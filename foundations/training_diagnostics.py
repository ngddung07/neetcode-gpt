import torch
import torch.nn as nn
from typing import List, Dict


class TrainingDiagnostics:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        output = []
        curr = x
        # Run with torch.no_grad(). Round to 4 decimals.
        with torch.no_grad():
            for layer in model:
                curr = layer(curr)
                if isinstance(layer, nn.Linear): # After each nn.Linear, 
                    # record: mean, std, dead_fraction
                    mean = torch.round(curr.mean(), decimals = 4).item()
                    std = torch.round(curr.std(), decimals = 4).item()
                    dead_fraction = round((curr <= 0).all(dim=0).sum().item() / curr.shape[1], 4)
                    output.append({'mean': mean, 'std': std, 'dead_fraction': dead_fraction})
        return output


    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Call model.zero_grad() first. 
        model.zero_grad()
        # Forward pass with nn.MSEloss
        y_hat = model(x).requires_grad_(True)
        criterion = nn.MSELoss(reduction='mean')
        loss = criterion(y_hat, y)
        # Backward pass
        loss.backward()
        output = []
        for layer in model:
            if isinstance(layer, nn.Linear): # For each nn.Linear layer's
                # weight gradient,
                w_grad = layer.weight.grad
                # record: mean, std, norm, round to 4 decimals.
                mean, std, norm = torch.round(w_grad.mean(), decimals = 4).item(), torch.round(w_grad.std(), decimals = 4).item(), torch.round(w_grad.norm(), decimals = 4).item()
                output.append({'mean': mean, 'std': std, 'norm': norm})
        return output


    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        # 'dead_neurons' if any layer has dead_fraction > 0.5
        if any(frac > 0.5 for frac in [stat['dead_fraction'] for stat in activation_stats]):
            return 'dead_neurons'
        # 'exploding_gradients' if any layer gradient norm > 1000
        if any(norm > 1000 for norm in [stat['norm'] for stat in gradient_stats]):
            return 'exploding_gradients'
        # 'vanishing_gradients' if last layer gradient norm < 1e-5
        if gradient_stats[-1]['norm'] < 1e-5:
            return 'vanishing_gradients'
        # Check activation std for all layers
        std_gradient = [stat['std'] for stat in activation_stats]
        # 'vanishing_gradients' if any std < 0.1
        if any(std < 0.1 for std in std_gradient):
            return 'vanishing_gradients'
        # 'exploding_gradients' if any std > 10.0
        if any(std > 10.0 for std in std_gradient):
            return 'exploding_gradients'
        # 'healthy' if none of the above
        return 'healthy'
