import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float, log_every: int = 0) -> float:  # + optional progress bar every log_every steps
        # Train the GPT model using AdamW and cross_entropy loss.
        N = len(data)
        device = next(model.parameters()).device  # the device the model lives on
        data = data.to(device)  # batches must be on the model's device
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(epochs):
            # For each epoch: seed with torch.manual_seed(epoch)
            torch.manual_seed(epoch)
            indices = torch.randint(low = 0, high = N - context_length, size = (batch_size, 1)).to(device)  # drawn on CPU (same seeds), then moved
            bounds = indices + torch.arange(context_length, device=device)  # created on the model's device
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
            if log_every and (epoch + 1) % log_every == 0:  # progress bar with the current loss
                print(f"[{'#' * ((epoch + 1) * 30 // epochs):<30}] {epoch + 1}/{epochs}  loss {loss.item():.4f}")  # 30-char bar, step count, loss
        # Return the final loss rounded to 4 decimals.
        return round(loss.item(), 4)


if __name__ == "__main__":
    # Grouped-query attention (GQA) + KV cache version of the pretrained Drake GPT.
    # weights.pt has no lyrics text, so the GQA model starts from the pretrained weights
    # (K/V heads mean-pooled) and is briefly uptrained on text sampled from the original model.
    import os

    from data import DRAKE_INT_TO_CHAR, Dataset
    from model import DRAKE_HPARAMS, DRAKE_SONG_STRUCTURE, REPO_DIR, load_drake_gpt, load_drake_gqa
    from generate import Solution as Generator

    NUM_KV_HEADS = 3        # 6 query heads share 3 K/V heads (groups of 2); must divide num_heads
    UPTRAIN_STEPS = 500     # 250 left the 256-position embeddings under-trained (garbled lyrics past 128 chars)
    BATCH_SIZE = 64         # windows per step, each GQA_CONTEXT_LENGTH (256) characters long
    LR = 1e-4
    LOG_EVERY = 50          # progress bar every 50 training steps
    TEACHER_STREAMS, TEACHER_CHARS = 64, 2000   # 128k characters of training text
    SEED = 1                # sampling seed for both songs
    GQA_CONTEXT_LENGTH = 256  # GQA model's context window; the original stays at its pretrained 128

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context_length = DRAKE_HPARAMS["context_length"]

    # ---- 1. models ----
    teacher = load_drake_gpt(device)
    student = load_drake_gqa(device, NUM_KV_HEADS, GQA_CONTEXT_LENGTH)  # position embeddings stretched to 256

    # ---- 2. training text sampled from the original model (cached on disk) ----
    corpus_path = os.path.join(REPO_DIR, "teacher_samples.pt")
    if not os.path.exists(corpus_path):
        print(f"Sampling {TEACHER_STREAMS * TEACHER_CHARS:,} characters from the original model...")
        torch.save(Dataset().sample_corpus(teacher, TEACHER_STREAMS, TEACHER_CHARS, context_length).cpu(), corpus_path)
    train_data = torch.load(corpus_path, weights_only=True).reshape(-1)

    # ---- 3. uptrain the GQA model with Solution.train (AdamW + cross-entropy) ----
    student.train()
    Solution().train(student, train_data, UPTRAIN_STEPS, GQA_CONTEXT_LENGTH, BATCH_SIZE, LR, log_every=LOG_EVERY)
    student.eval()

    # ---- 4. a structured song from both models ----
    context = torch.zeros((1, 1), dtype=torch.int64, device=device)
    with torch.no_grad():
        print("\n===== original =====\n" + Generator().generate_song(teacher, DRAKE_SONG_STRUCTURE, context, context_length, DRAKE_INT_TO_CHAR, seed=SEED))
        print("\n===== GQA =====\n" + Generator().generate_song(student, DRAKE_SONG_STRUCTURE, context, GQA_CONTEXT_LENGTH, DRAKE_INT_TO_CHAR, seed=SEED))
