import torch
from torchtyping import TensorType
from typing import Tuple

class Loader:
    def create_batches(self, data: TensorType[int], context_length: int, batch_size: int) -> Tuple[TensorType[int], TensorType[int]]:
        # data: 1D tensor of encoded text (integer token IDs)
        # context_length: number of tokens in each training example
        # batch_size: number of examples per batch
        #
        # Return (X, Y) where:
        # - X has shape (batch_size, context_length)
        # - Y has shape (batch_size, context_length)
        # - Y is X shifted right by 1 (Y[i][j] = data[start_i + j + 1])
        #
        # Use torch.manual_seed(0) before generating random start indices
        # Use torch.randint to pick random starting positions
        # Brute force method (suboptimal)
        '''
        N = len(data)
        X, Y = torch.empty(batch_size, context_length, dtype=int), torch.empty(batch_size, context_length, dtype=int)
        torch.manual_seed(0)
        for i in range(batch_size):
            start = torch.randint(low = 0, high = N - context_length, size = (1,))
            X[i, :] = data[start : start + context_length]
            Y[i, :] = data[start + 1 : start + 1 + context_length]
        return (X, Y)
        '''
        # Pytorch optimized method
        N = len(data)
        torch.manual_seed(0)
        indices = torch.randint(low = 0, high = N - context_length, size = (batch_size, 1)).to(data.device)
        bounds = indices + torch.arange(context_length, device=data.device)
        X, Y = data[bounds], data[bounds + 1]
        return (X, Y)