# My GPT — Built from Scratch

> Assembled from the NeetCode ML course on [NeetCode.io](https://neetcode.io)
> Built by **Nguyen Dang Dung** on November 29, 2026

The course problems progressively build from gradient descent fundamentals all the way to a working GPT.
The core of every file is code I wrote and submitted while completing the course. On top of that, the
project loads the course's pretrained Drake-lyrics GPT and adds a grouped-query-attention + KV-cache
version of it, with an experiment comparing the two.

## Quick Start

```bash
pip install -r requirements.txt
python generate.py   # 5000 characters of Drake-style lyrics from the pretrained GPT
python train.py      # GQA + KV-cache experiment (see below)
```

The first run `git clone`s the pretrained weights (~19 MB) from
[gptandchill/drake-lyric-generator](https://github.com/gptandchill/drake-lyric-generator)
into `drake-lyric-generator/`. Both scripts use a CUDA GPU when one is available and fall back to the CPU.

## Project Structure

Each course solution is a class named after its file, so everything can be imported by name,
e.g. `from foundations import Softmax` or `from data import Loader`.

```
generate.py     Solution.generate: sample text from a GPT
                Solution.generate_song: sample a song with planned sections and a repeating chorus
                __main__: load the pretrained GPT and print 5000 characters
train.py        Solution.train: GPT training loop (AdamW + cross-entropy, optional progress bar)
                __main__: GQA + KV-cache experiment

model/          Attention, Transformer, GPT architecture
  attention.py                SingleHeadAttention: causal self-attention head
  multi_head_attention.py     MultiHeadedSelfAttention
  transformer.py              TransformerBlock (pre-LayerNorm)
  gpt.py                      GPT: embeddings + transformer blocks + vocabulary projection
  grouped_query_attention.py  GroupedQueryAttention (optional KV cache), plus
                              GQATransformerBlock / GQAGPT: gpt.py's block and GPT using GQA
  kv_cache.py                 KVCache, CachedAttention, generate_cached (KV-cached sampling)
  pretrained.py               DRAKE_SONG_STRUCTURE; loads the pretrained Drake GPT (load_drake_gpt) and converts it
                              to GQA by mean-pooling K/V heads (load_drake_gqa)
  normalization.py            Normalization: layer normalization
  batch_normalization.py      BatchNormalization
  rms_normalization.py        RMSNormalization
  embeddings.py               Embeddings: embedding lookup
  positional_encoding.py      PositionalEncoding: sinusoidal positional encoding

data/           Data pipeline
  tokenizer.py                Tokenizer: BPE merges
  vocab.py                    Vocab: character-level vocabulary; DRAKE_INT_TO_CHAR
  loader.py                   Loader: batched training data loader
  dataset.py                  Dataset: GPT dataset preparation; sample_corpus (text from a model)
  nlp_preprocessing.py        NLPPreprocessing
  tokenizer_utils.py          TokenizerUtils: tokenization edge cases

foundations/    Neural network primitives built from scratch
  gradient_descent.py, activations.py, softmax.py, loss.py, linear_regression.py,
  linear_regression_training.py, neuron.py, backprop.py, multi_layer_backprop.py, mlp.py,
  weight_init.py, pytorch_basics.py, digit_classifier.py, sentiment.py, training_loop.py,
  dead_relu_detector.py, training_diagnostics.py
```

## GQA + KV-cache experiment (`python train.py`)

The pretrained GPT uses multi-head attention with 6 key/value heads per layer. `train.py` builds a
grouped-query-attention version where 6 query heads share 3 K/V heads, initialised by mean-pooling each
pair of pretrained K/V heads (the method from the GQA paper, Ainslie et al. 2023). Its context window
is 256 characters (the original's is 128): the 128 learned position embeddings are stretched over 256
positions by linear interpolation. Because the weights
repo contains no lyrics text, the GQA model is then uptrained for 500 steps with `Solution.train`
(AdamW + cross-entropy) on 128k characters sampled from the original model, cached in
`drake-lyric-generator/teacher_samples.pt`.

It prints a progress bar with the loss every 50 training steps, then a structured song from the
original GPT and from the GQA model, made with `Solution.generate_song` (generate.py): each planned
section header (`[Intro]`, `[Verse 1: Drake]`, `[Chorus: Drake]`, ...) is fed into the context for the
model to continue, and a repeated section (the chorus) reuses its first text word for word, since the
128-character context window can't remember it.

GQA and KV caching are speed and memory techniques, not quality improvements: expect the GQA lyrics to
be about as good as the original's, not better.

## Course

This project was built by completing the [NeetCode ML Course](https://neetcode.io/practice?tab=coreSkills&topic=Machine+Learning):
- Math Foundations (gradient descent, activations, loss functions)
- Neural Networks from scratch (neuron, backprop, MLP)
- PyTorch fundamentals
- NLP pipeline (embeddings, tokenization, attention)
- Transformer architecture
- GPT model + text generation
