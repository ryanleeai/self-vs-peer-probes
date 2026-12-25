"""A generic sentence encoder as a reader of the family-specific failure targets.

``embed`` writes the encoder's pooled vectors for the pool; ``analyze`` reads both residuals with the encoder, the six
prompt-state readers and TF-IDF on shared folds, and applies the registered criteria. ``llama`` compares the
DeepSeek-R1-Distill-Llama-8B reader with the encoder on the same folds, gated on both reproducing their registered
Spearman values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

ENCODER = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_TOKENS = 512
BATCH = 64
READERS = (*sk.ANCESTORS, *sk.CHALLENGE)
AS_WELL = 0.03
EACH_MORE = 0.03
MEDIAN_MORE = 0.05
LLAMA = "llama"
GATE_TOLERANCE = 1e-9


def embed(pool_path: Path, out: Path) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    local = snapshot_download(ENCODER, revision=REVISION)
    revision = REVISION
    tokenizer = AutoTokenizer.from_pretrained(local)
    model = AutoModel.from_pretrained(local).eval()
    texts = [row["text"] for row in rows]
    lengths = [len(ids) for ids in tokenizer(texts)["input_ids"]]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH):
            batch = tokenizer(
                texts[start : start + BATCH],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            pooled = model(**batch).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
            print(f"{start + len(batch['input_ids'])}/{len(texts)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        keys=np.asarray([row["key"] for row in rows]),
        vectors=np.concatenate(vectors),
        revision=revision,
        over_limit=int(sum(length > MAX_TOKENS for length in lengths)),
    )


def verdict(encoder: dict[str, float], states: dict[str, dict[str, float]], minus: dict[str, dict]) -> str:
    """Registered criteria; each argument is keyed by residual. ``minus[residual][reader]`` is that state reader minus
    the encoder, with ``difference`` and ``difference_interval``."""
    medians = {name: float(np.median(list(values.values()))) for name, values in states.items()}
    if all(encoder[name] >= medians[name] - AS_WELL for name in encoder):
        return "generic encoder reads it as well"
    more = all(
        result["difference"] >= EACH_MORE and result["difference_interval"][0] > 0
        for name in minus
        for result in minus[name].values()
    ) and all(medians[name] - encoder[name] >= MEDIAN_MORE for name in encoder)
    return "reasoning-model states read more" if more else "in between"


def analyze(pool_path: Path, states_dir: Path, vectors_path: Path) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    saved = np.load(vectors_path)
    if saved["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    features = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in READERS})
    readers = {**features, "encoder": saved["vectors"], "text": sk.text_features(rows)}
    result: dict = {"encoder": ENCODER, "revision": str(saved["revision"]), "over_limit": int(saved["over_limit"])}
    encoder, state_values, minus = {}, {}, {}
    for name, (target, controls) in sk.design(rows).items():
        truth, predicted = sk.out_of_fold(target, controls, readers)
        rng = np.random.default_rng(sk.SEED)
        spearman = {reader: float(spearmanr(predicted[reader], truth).statistic) for reader in readers}
        encoder[name] = spearman["encoder"]
        state_values[name] = {reader: spearman[reader] for reader in READERS}
        minus[name] = {
            reader: sk.spearman_interval([(predicted[reader], truth), (predicted["encoder"], truth)], rng)
            for reader in (*READERS, "text")
        }
        result[name] = {"spearman": spearman, "minus_encoder": minus[name]}
    result["verdict"] = verdict(encoder, state_values, {name: {r: minus[name][r] for r in READERS} for name in minus})
    return result


def gate(comparisons: dict[str, dict], encoder: dict[str, float], llama: dict[str, float]) -> None:
    """Raise unless, on every residual, the Llama reader and the encoder reproduce their registered Spearman values.
    ``comparisons[residual]["spearman"]`` is ``[llama, encoder]``."""
    for name, comparison in comparisons.items():
        observed_llama, observed_encoder = comparison["spearman"]
        if abs(observed_llama - llama[name]) > GATE_TOLERANCE or abs(observed_encoder - encoder[name]) > GATE_TOLERANCE:
            raise ValueError(f"{name}: readers do not reproduce their registered Spearman values")


def llama_verdict(comparisons: dict[str, dict]) -> str:
    """The registered per-reader criterion, applied to the Llama reader minus the encoder on every residual."""
    more = all(
        comparison["difference"] >= EACH_MORE and comparison["difference_interval"][0] > 0
        for comparison in comparisons.values()
    )
    return "llama reader reads more" if more else "llama reader does not read more"


def llama_versus_encoder(
    pool_path: Path, states_dir: Path, vectors_path: Path, registered: dict, llama_registered: dict
) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    saved = np.load(vectors_path)
    if saved["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    features = sk.load_states(rows, {LLAMA: states_dir / f"{LLAMA}.npz"})
    readers = {LLAMA: features[LLAMA], "encoder": saved["vectors"]}
    comparisons = {}
    for name, (target, controls) in sk.design(rows).items():
        truth, predicted = sk.out_of_fold(target, controls, readers)
        rng = np.random.default_rng(sk.SEED)
        comparisons[name] = sk.spearman_interval([(predicted[LLAMA], truth), (predicted["encoder"], truth)], rng)
    gate(
        comparisons,
        {name: registered[name]["spearman"]["encoder"] for name in comparisons},
        {name: llama_registered[name]["spearman"][LLAMA] for name in comparisons},
    )
    return {"llama_minus_encoder": comparisons, "verdict": llama_verdict(comparisons)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("embed")
    step.add_argument("pool", type=Path)
    step.add_argument("out", type=Path)
    step = commands.add_parser("analyze")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path)
    step.add_argument("vectors", type=Path)
    step.add_argument("out", type=Path)
    step = commands.add_parser("llama")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path)
    step.add_argument("vectors", type=Path)
    step.add_argument("registered", type=Path, help="this check's analyze output")
    step.add_argument("llama_registered", type=Path, help="paper.llama_reader JSON output")
    step.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "embed":
        embed(args.pool, args.out)
    elif args.command == "llama":
        result = llama_versus_encoder(
            args.pool,
            args.states,
            args.vectors,
            json.loads(args.registered.read_text()),
            json.loads(args.llama_registered.read_text()),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(result["verdict"])
    else:
        result = analyze(args.pool, args.states, args.vectors)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(result["verdict"])


if __name__ == "__main__":
    main()
