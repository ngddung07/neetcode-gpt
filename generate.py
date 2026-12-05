import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution:
    def generate(self, model, new_chars: int, context: TensorType[int], context_length: int, int_to_char: dict) -> str:
        # Do not alter the fixed code below — it ensures reproducible test output.

        generator = torch.manual_seed(0)
        initial_state = generator.get_state()
        gen_context = context
        for i in range(new_chars):
            # 1. Crop context to context_length if it exceeds it: context[:, -context_length:]
            # 2. Run model(text) -> take last position's logits
            logits = model(gen_context[:, -context_length:])
            # -> apply softmax(dim=-1)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            # 3. Sample next token with torch.multinomial(probs, 1, generator=generator)
            # The line where you call torch.multinomial(). Pass in the generator as well.
            sample = torch.multinomial(probs, 1, generator=generator)
            generator.set_state(initial_state)
            # 4. Append sampled token to context with torch.cat
            gen_context = torch.cat((gen_context, sample), dim=-1)
        # 5. Map token to character using int_to_char and accumulate result
        token_to_char = []
        for token in gen_context[:, -new_chars:].reshape(-1):
            token_to_char.append(int_to_char[int(token)])
        return "".join(token_to_char)

        # Once your code passes the test, check out the Colab link to see your code generate new Drake lyrics!
