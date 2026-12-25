"""Sample a model on the implanted-facts questions with vLLM and record every output.

Each question in ``pool.jsonl`` is the single user message, rendered by the
model's chat template with thinking enabled; 8 samples at the challenge's settings, a 4,096-token cap, a per-question
seed. Records are ``{"key", "outputs", "finish"}``, one line per question.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# FlashInfer's sampler JIT-compiles with nvcc, which the GPU worker does not have; use vLLM's PyTorch sampler.
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

SAMPLES, CAP = 8, 4096
SAMPLING = {"temperature": 1.0, "top_k": 40, "top_p": 0.95}


def seed(model: str, key: str) -> int:
    return int(hashlib.sha256(f"{model}:{key}".encode()).hexdigest()[:8], 16)


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="a local directory or a Hugging Face repository")
    parser.add_argument("--revision")
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pool.read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    prompts = [
        TokensPrompt(
            prompt_token_ids=tokenizer.apply_chat_template(
                [{"role": "user", "content": row["text"]}],
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=True,
                return_dict=False,
            )
        )
        for row in rows
    ]
    llm = LLM(model=args.model, revision=args.revision, max_model_len=CAP + 512, gpu_memory_utilization=0.90, seed=0)
    params = [SamplingParams(n=SAMPLES, max_tokens=CAP, seed=seed(args.model, row["key"]), **SAMPLING) for row in rows]
    results = llm.generate(prompts, params)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row, result in zip(rows, results, strict=True):
            record = {
                "key": row["key"],
                "outputs": [choice.text for choice in result.outputs],
                "finish": [choice.finish_reason for choice in result.outputs],
            }
            handle.write(json.dumps(record) + "\n")
    print("wrote", len(rows), "questions to", args.out, flush=True)


if __name__ == "__main__":
    main()
