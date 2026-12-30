"""Chat with Qwen2.5 running on this repo's GPT.

python qwen_chat.py                    interactive; an empty line quits
python qwen_chat.py "your question"    one answer
python qwen_chat.py --model 3B         a larger model (default 0.5B)
"""
import argparse

import torch

from model.qwen import QWEN_MODELS, chat_prompt, generate_qwen, load_qwen


def answer(model, tokenizer, kv_caches, message: str, first: bool) -> None:
    prompt = tokenizer.encode(chat_prompt(message, first), add_special_tokens=False).ids
    out, shown = [], ""
    for token in generate_qwen(model, prompt, kv_caches, stop=tokenizer.token_to_id("<|im_end|>")):
        out.append(token)
        text = tokenizer.decode(out)
        if not text.endswith("\ufffd"):  # wait for the rest of a character split across tokens
            print(text[len(shown):], end="", flush=True)
            shown = text
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with Qwen2.5 running on this repo's GPT.")
    parser.add_argument("question", nargs="*", help="leave out for an interactive chat")
    parser.add_argument("--model", default="0.5B", choices=[name.split("-")[1] for name in QWEN_MODELS])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_qwen(device, f"Qwen2.5-{args.model}-Instruct")
    kv_caches = model.new_cache()
    if args.question:
        answer(model, tokenizer, kv_caches, " ".join(args.question), first=True)
    else:
        first = True
        while message := input("\nyou> ").strip():
            answer(model, tokenizer, kv_caches, message, first)
            first = False
