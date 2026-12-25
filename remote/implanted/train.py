"""LoRA-train Olmo-3-7B-Think on the trained invented facts and save the merged model.

Reads ``train.jsonl`` from ``paper.implanted facts``: plain-text statements
(``text``) and chats (``messages``, rendered with the model's chat template, thinking enabled). Loss is on every token.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "allenai/Olmo-3-7B-Think"
REVISION = "d97e442d7cc678210054dbcc9b440894d62c89a4"
RANK, ALPHA, DROPOUT = 32, 64, 0.05
RATE, EPOCHS, BATCH, WARMUP = 2e-4, 8, 16, 20
MAX_TOKENS = 256
SEED = 0


def encode(tokenizer, example: dict) -> list[int]:
    if "messages" in example:
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, enable_thinking=True)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    else:
        ids = tokenizer(example["text"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"an example of {example['key']} has {len(ids)} tokens")
    return ids


def batches(encoded: list[list[int]], pad: int, rng: random.Random):
    order = list(range(len(encoded)))
    rng.shuffle(order)
    for start in range(0, len(order), BATCH):
        chunk = [encoded[i] for i in order[start : start + BATCH]]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), pad)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, values in enumerate(chunk):
            ids[row, : len(values)] = torch.tensor(values)
            mask[row, : len(values)] = 1
        labels = ids.masked_fill(mask == 0, -100)
        yield ids, mask, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    examples = [json.loads(line) for line in args.train.read_text().splitlines()]
    encoded = [encode(tokenizer, example) for example in examples]
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to("cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    config = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules="all-linear")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RATE)
    total = EPOCHS * math.ceil(len(encoded) / BATCH)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / WARMUP, max(0.0, (total - step) / (total - WARMUP)))
    )
    model.train()
    step, start = 0, time.monotonic()
    for epoch in range(EPOCHS):
        for ids, mask, labels in batches(encoded, pad, rng):
            loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda()).loss
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total:
                print(
                    f"epoch {epoch + 1} step {step}/{total} loss {loss.item():.4f} {time.monotonic() - start:.0f} s",
                    flush=True,
                )
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
