"""Last prompt-token states of a model on the question pool, as ``paper.self_knowledge.prefill`` takes them.

The question is the single user message, rendered by the model's chat
template with thinking enabled, truncated at 2,048 tokens; the hidden state of the last prompt token at the middle
layer and at the final layer. Writes ``keys``, ``middle``, ``final`` and ``middle_layer`` to an ``.npz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MAX_TOKENS = 2048


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--revision")
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pool.read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    network = AutoModel.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).to("cuda").eval()
    middle = network.config.get_text_config().num_hidden_layers // 2
    states: dict[str, list[np.ndarray]] = {"middle": [], "final": []}
    for index, row in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["text"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=MAX_TOKENS)
        with torch.inference_mode():
            output = network(**ids.to("cuda"), output_hidden_states=True, use_cache=False)
        states["middle"].append(output.hidden_states[middle][0, -1].float().cpu().numpy())
        states["final"].append(output.last_hidden_state[0, -1].float().cpu().numpy())
        if index % 500 == 0:
            print(f"prefilled {index}/{len(rows)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        keys=[row["key"] for row in rows],
        middle=np.asarray(states["middle"], np.float32),
        final=np.asarray(states["final"], np.float32),
        middle_layer=middle,
    )


if __name__ == "__main__":
    main()
