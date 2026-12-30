# Qwen2.5-3B-Instruct: answers to basic knowledge questions

Generated on 2026-12-30 by this repo's GPT code ([`model/qwen.py`](model/qwen.py)) with the official weights.
Each question was a new chat. Temperature 0, so the model always takes its most likely token.
The answers are copied exactly; the checks below them are not from the model.

## 1. What is the capital of Australia, and in which part of the country is it?

> The capital of Australia is Canberra. Canberra is located in the southeastern part of the country, situated on the western bank of the Molonglo River, approximately 300 kilometers (186 miles) southwest of Sydney and 1,139 kilometers (708 miles) north of Melbourne.

**Partly right.** Canberra and the southeast are correct, and so is the rough distance to Sydney. The Melbourne part is wrong: Canberra is northeast of Melbourne, and the distance is about 660 km by road, not 1,139 km.

## 2. Explain what a KV cache does in a transformer, in three sentences.

> A KV (Key-Value) cache in a transformer model, such as a transformer-based language model, is a component designed to store frequently accessed data in memory, allowing for faster access times compared to reading from disk. This cache helps in reducing the latency of queries by providing quick lookups for embeddings, parameters, or intermediate results, thereby improving the efficiency and speed of the model's operations.

**Wrong.** This describes a general data cache. In a transformer, the KV cache stores the keys and values of earlier tokens, so they are not computed again for each new token. See [`model/kv_cache.py`](model/kv_cache.py).

## 3. Name three planets.

> Sure! Here are three planets in our solar system:
>
> 1. **Mercury** - The closest planet to the Sun, known for its extreme temperature variations.
> 2. **Venus** - Often called Earth's "sister planet" due to its similar size and composition, though it has a very thick, toxic atmosphere.
> 3. **Mars** - Known as the "Red Planet" due to the reddish appearance caused by iron oxide (rust) on its surface, and it is the planet most explored by robotic spacecraft.

**Right.**

## How it ran

- GPU: NVIDIA RTX 3050 Laptop, 6 GB. The weights take 6.2 GB in 16-bit, so about 0.25 GB spilled into shared memory.
- Speed: about 12 tokens per second.
- Check against Hugging Face's Qwen2: in 32-bit, the first 12 of 36 layers pick the same top token at every position tested. In 16-bit, the full model agrees on 96% to 97% of positions, because rounding flips near-ties.
