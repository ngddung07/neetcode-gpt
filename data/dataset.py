import torch
from typing import List, Tuple

class Dataset:
    @torch.no_grad()
    def sample_corpus(self, model, streams: int, new_chars: int, context_length: int) -> torch.Tensor:
        # generate.py's Solution.generate, batched over `streams` sequences and returning token ids
        device = next(model.parameters()).device
        generator = torch.Generator(device=device).manual_seed(0)
        gen_context = torch.zeros((streams, 1), dtype=torch.int64, device=device)  # `streams` start tokens instead of 1
        for i in range(new_chars):
            logits = model(gen_context[:, -context_length:])
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            sample = torch.multinomial(probs, 1, generator=generator)
            gen_context = torch.cat((gen_context, sample), dim=-1)
        return gen_context[:, 1:]  # token ids (not characters), without the start token

    def batch_loader(self, raw_dataset: str, context_length: int, batch_size: int) -> Tuple[List[List[str]], List[List[str]]]:
        # 1. Tokenize by splitting on whitespace: raw_dataset.split()
        # 2. Generate batch_size random start indices using torch.randint()
        #    Range: [0, len(tokens) - context_length)
        # 3. For each index i, X = tokens[i:i+context_length], Y = tokens[i+1:i+1+context_length]
        torch.manual_seed(0)
        data = raw_dataset.split(" ")
        N = len(data)
        indices = list(torch.randint(low = 0, high = N - context_length, size = (batch_size, 1)))
        X = [data[start: start + context_length] for start in indices]
        Y = [data[start + 1: start + 1 + context_length] for start in indices]
        return (X, Y)
