import torch
import torch.nn as nn
from torchtyping import TensorType

class Sentiment(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)
        # Layers: Embedding(vocabulary_size, 16) -> Linear(16, 1) -> Sigmoid
        self.embedding = nn.Embedding(vocabulary_size, 16)
        self.linear = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: TensorType[int]) -> TensorType[float]:
        # The embedding layer outputs a B, T, embed_dim tensor
        embedded_x = self.embedding(x)
        # but average it into a B, embed_dim tensor before using the Linear layer
        avg_embedded_x = embedded_x.mean(dim=1)
        # Return a B, 1 tensor and round to 4 decimal places
        lin_x = self.linear(avg_embedded_x)
        output = self.sigmoid(lin_x)
        return torch.round(output, decimals=4)
