import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List, Tuple  # for generate_song's structure argument

class Solution:
    def generate(self, model, new_chars: int, context: TensorType[int], context_length: int, int_to_char: dict) -> str:
        generator = torch.Generator(device=context.device).manual_seed(0)  # private generator: GPT.forward re-seeds the global one each call
        gen_context = context
        token_to_char = []
        for i in range(new_chars):
            # 1. Crop context to context_length if it exceeds it: context[:, -context_length:]
            # 2. Run model(text) -> take last position's logits
            logits = model(gen_context[:, -context_length:])
            # -> apply softmax(dim=-1)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            # 3. Sample next token with torch.multinomial(probs, 1, generator=generator)
            # The line where you call torch.multinomial(). Pass in the generator as well.
            sample = torch.multinomial(probs, 1, generator=generator)
            # 4. Append sampled token to context with torch.cat
            gen_context = torch.cat((gen_context, sample), dim=-1)
            # 5. Map token to character using int_to_char and accumulate result
            token_to_char.append(int_to_char[int(sample)])
        return "".join(token_to_char)

    def generate_song(self, model, structure: List[Tuple[str, int]], context: TensorType[int], context_length: int, int_to_char: dict, seed: int = 0) -> str:  # structure: [(section header, chars), ...]
        generator = torch.Generator(device=context.device).manual_seed(seed)  # seedable private generator
        char_to_int = {char: idx for idx, char in int_to_char.items()}  # to feed section headers into the context
        gen_context = context
        token_to_char = []
        sections = {}  # header -> generated text, so a repeated section (the chorus) is reused word for word
        for header, section_chars in structure:  # one pass per song section
            prompt = ("\n" if token_to_char else "") + header + "\n" + sections.get(header, "")  # blank line, header, and the saved text if repeated
            gen_context = torch.cat((gen_context, torch.tensor([[char_to_int[c] for c in prompt]], device=context.device)), dim=-1)  # prompt goes into the context
            token_to_char.append(prompt)
            if header in sections:  # repeated section: already pasted (the original is far outside the context window)
                continue
            section = []  # this section's characters
            i = 0
            while i < section_chars or (section[-1] != "\n" and i < section_chars + 200):  # at least section_chars, then finish the line
                # 1. Crop context to context_length if it exceeds it: context[:, -context_length:]
                # 2. Run model(text) -> take last position's logits
                logits = model(gen_context[:, -context_length:])
                logits[:, -1, char_to_int["["]] = float('-inf')  # no '[': only the planned headers start sections
                # -> apply softmax(dim=-1)
                probs = torch.softmax(logits[:, -1, :], dim=-1)
                # 3. Sample next token with torch.multinomial(probs, 1, generator=generator)
                sample = torch.multinomial(probs, 1, generator=generator)
                # 4. Append sampled token to context with torch.cat
                gen_context = torch.cat((gen_context, sample), dim=-1)
                # 5. Map token to character using int_to_char and accumulate result
                section.append(int_to_char[int(sample)])  # into this section, saved below
                i += 1
            sections[header] = "".join(section)  # remember the section in case it repeats
            token_to_char.append(sections[header])
        return "".join(token_to_char)


if __name__ == "__main__":
    from data import DRAKE_INT_TO_CHAR
    from model import DRAKE_HPARAMS, DRAKE_SONG_STRUCTURE, load_drake_gpt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_drake_gpt(device)  # model/gpt.py's GPT + the pretrained weights (git cloned on first run)
    context = torch.zeros((1, 1), dtype=torch.int64, device=device)  # start from token 0
    with torch.no_grad():
        print(Solution().generate_song(model, DRAKE_SONG_STRUCTURE, context, DRAKE_HPARAMS["context_length"], DRAKE_INT_TO_CHAR))
