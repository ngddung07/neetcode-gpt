import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # Train the GPT model using AdamW and cross_entropy loss.
        N = len(data)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(epochs):
            # For each epoch: seed with torch.manual_seed(epoch)
            torch.manual_seed(epoch)
            indices = torch.randint(low = 0, high = N - context_length, size = (batch_size, 1))
            bounds = indices + torch.arange(context_length)
            # sample batches from data,
            X, Y = data[bounds], data[bounds + 1]
            logits = model(X)
            # convert to flat logits
            logits_flat = logits.reshape(-1, logits.shape[2])
            targets_flat = Y.reshape(-1)
            # run forward/backward, update weights.
            loss = F.cross_entropy(logits_flat, targets_flat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Return the final loss rounded to 4 decimals.
        return round(loss.item(), 4)


