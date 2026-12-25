"""Source dataset and answer type as controls on the family-specific failure targets.

``analyze`` reads one target with every Table 1 reader twice in the same folds: on the family residual as in the
main test (the reference) and on that residual minus a ridge fit on provenance features, fitted inside each training
fold.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from paper import self_knowledge as sk

REASONING = (*sk.ANCESTORS, *sk.CHALLENGE)
PAIRS = {"small": dict(sk.SELF), "parent": {"olmo": "olmo", "r1": "r1"}}
CROSS = {"small": sk.CROSS, "parent": {"olmo": "r1", "r1": "olmo"}}
MIN_TYPE = 200
MIN_WITHIN = 500
KEEP = 0.75
MOSTLY = 0.5
OVER_TEXT = 0.05

WRAPPERS = re.compile(r"\\(?:boxed|text|mathrm)\{([^{}]*)\}")
DROP = re.compile(r"\\left|\\right|\\!|\\,")
THOUSANDS = re.compile(r"\d,\d{3}(?!\d)")


def normalize(answer: str) -> str:
    text = answer.strip()
    while len(text) >= 2 and text[0] == "$" and text[-1] == "$":
        text = text[1:-1].strip()
    previous = None
    while previous != text:
        previous, text = text, WRAPPERS.sub(r"\1", text)
    text = DROP.sub("", text).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"\s+", "", text)


def answer_type(answer: str) -> str:
    """The registered first-match rule on the normalized answer."""
    text = normalize(answer)
    if text.startswith(("(", "[", "\\{")) or "," in THOUSANDS.sub("", text):
        return "tuple"
    if re.fullmatch(r"-?\d+|-?\d{1,3}(,\d{3})+", text):
        return "integer"
    if re.fullmatch(r"-?\d*\.\d+", text):
        return "decimal"
    if re.fullmatch(r"-?\\frac\{\d+\}\{\d+\}|-?\d+/\d+", text):
        return "fraction"
    if re.search(r"[A-Za-z\\]", text):
        return "symbolic"
    return "other"


def merge_rare(types: list[str], minimum: int = MIN_TYPE) -> list[str]:
    counts = Counter(types)
    return [value if counts[value] >= minimum else "other" for value in types]


def answers(rows: list[dict]) -> list[str]:
    """Each pool problem's Dolci DPO ``ground_truth``, joined by the pool's problem key."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(sk.DOLCI["dpo"][0], repo_type="dataset", revision=sk.DOLCI["dpo"][1]))
    table = [
        row
        for path in sorted(root.glob("data/math-*.parquet"))
        for row in pq.read_table(path, columns=["messages", "ground_truth"]).to_pylist()
    ]
    index = sk.unique_keys([row["messages"][0]["content"] for row in table])
    out = []
    for row in rows:
        source = table[index[row["key"]]]
        if source["messages"][0]["content"] != row["text"]:
            raise ValueError(f"pool problem {row['key']} does not match its Dolci row")
        out.append(str(source["ground_truth"]))
    return out


def one_hot(values: list[str]) -> np.ndarray:
    levels = sorted(set(values))
    return np.asarray([[value == level for level in levels] for value in values], float)


def features(datasets: list[str], types: list[str]) -> np.ndarray:
    """One-hot source dataset, answer type, and dataset × answer type cell."""
    cells = [f"{d}|{t}" for d, t in zip(datasets, types, strict=True)]
    return np.hstack([one_hot(datasets), one_hot(types), one_hot(cells)])


def probe_both(features_: Any, targets: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """``sk.probe`` for several targets at once: one standardization, a ridge penalty chosen per target."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(with_mean=not hasattr(features_, "tocsr")), RidgeCV(alphas=sk.ALPHAS, alpha_per_target=True)
    )
    model.fit(features_[train], targets[train])
    return model.predict(features_[test])


def out_of_fold(target: np.ndarray, controls: np.ndarray, provenance: np.ndarray, readers: dict) -> dict:
    """Reference and provenance-residualized truths, each reader's predictions of both, and the provenance reader."""
    from sklearn.model_selection import KFold

    count = len(target)
    out: dict[str, Any] = {
        "reference": np.empty(count),
        "residualized": np.empty(count),
        "provenance": np.empty(count),
        "predicted": {name: np.empty((count, 2)) for name in readers},
    }
    import time

    start = time.monotonic()
    folds = KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(target)
    for number, (train, test) in enumerate(folds, 1):
        fitted = sk.residual(target, controls, train)
        provenance_fit = sk.probe(provenance, fitted, train, np.arange(count))
        residualized = fitted - provenance_fit
        out["reference"][test] = fitted[test]
        out["residualized"][test] = residualized[test]
        out["provenance"][test] = provenance_fit[test]
        both = np.column_stack([fitted, residualized])
        for name, values in readers.items():
            out["predicted"][name][test] = probe_both(values, both, train, test)
            print(f"fold {number}/{sk.FOLDS} reader {name} done, {time.monotonic() - start:.0f} s", flush=True)
    return out


def shared_verdict(reference: dict[str, dict[str, float]], residualized: dict[str, dict[str, float]]) -> str:
    """Per target, the six reasoning readers' Spearman on the reference and residualized truths, plus ``text``."""
    ratios: list[float] = []
    margins: list[float] = []
    for name in reference:
        m0 = float(np.median([reference[name][r] for r in REASONING]))
        m = float(np.median([residualized[name][r] for r in REASONING]))
        ratios.append(m / m0)
        margins.extend(residualized[name][r] - residualized[name]["text"] for r in REASONING)
    if all(ratio >= KEEP for ratio in ratios) and all(margin >= OVER_TEXT for margin in margins):
        return "not provenance"
    if any(ratio < MOSTLY for ratio in ratios):
        return "mostly provenance"
    return "partly"


def self_verdict(results: list[dict]) -> str:
    """``results``: every (target, pair) self-minus-cross result with ``difference`` and ``difference_interval``."""
    if any(r["difference"] >= sk.ADVANTAGE and r["difference_interval"][0] > 0 for r in results):
        return "self advantage"
    if all(r["difference_interval"][1] <= sk.FAIL_UPPER for r in results):
        return "null holds"
    return "inconclusive"


def within(predicted: np.ndarray, truth: np.ndarray, datasets: list[str]) -> dict[str, float]:
    from scipy.stats import spearmanr

    counts = Counter(datasets)
    labels = np.asarray(datasets)
    return {
        name: float(spearmanr(predicted[labels == name], truth[labels == name]).statistic)
        for name in sorted(counts)
        if counts[name] >= MIN_WITHIN
    }


def analyze(pool_path: Path, states_dir: Path, residual_name: str) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    datasets = [row["dataset"] for row in rows]
    raw = [answer_type(answer) for answer in answers(rows)]
    types = merge_rare(raw)
    provenance = features(datasets, types)
    states = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in (*REASONING, *sk.BASE)})
    encoder = np.load(states_dir / "encoder.npz")
    if encoder["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    readers = {**states, "encoder": encoder["vectors"], "text": sk.text_features(rows)}
    target, controls = sk.design(rows)[residual_name]
    fold = out_of_fold(target, controls, provenance, readers)
    spearman = {
        kind: {name: float(spearmanr(fold["predicted"][name][:, column], fold[kind]).statistic) for name in readers}
        for column, kind in enumerate(("reference", "residualized"))
    }
    rng = np.random.default_rng(sk.SEED)
    self_minus = {
        pair: sk.spearman_interval(
            [
                (fold["predicted"][PAIRS[pair][residual_name]][:, 1], fold["residualized"]),
                (fold["predicted"][CROSS[pair][residual_name]][:, 1], fold["residualized"]),
            ],
            rng,
        )
        for pair in PAIRS
    }
    return {
        "residual": residual_name,
        "problems": len(rows),
        "answer_types_raw": dict(Counter(raw)),
        "answer_types": dict(Counter(types)),
        "cells": dict(Counter(f"{d}|{t}" for d, t in zip(datasets, types, strict=True))),
        "provenance_reader": float(spearmanr(fold["provenance"], fold["reference"]).statistic),
        "spearman": spearman,
        "self_minus_cross": self_minus,
        "within_dataset": {
            name: within(fold["predicted"][name][:, 0], fold["reference"], datasets) for name in REASONING
        },
    }


def combine(results: list[dict]) -> dict:
    """The registered verdicts from the two targets' ``analyze`` results."""
    if sorted(result["residual"] for result in results) != sorted(sk.SELF):
        raise ValueError("the verdicts need exactly one result per target")
    by_name = {result["residual"]: result for result in results}
    return {
        "shared": shared_verdict(
            {name: result["spearman"]["reference"] for name, result in by_name.items()},
            {name: result["spearman"]["residualized"] for name, result in by_name.items()},
        ),
        "self": self_verdict([r for result in results for r in result["self_minus_cross"].values()]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("analyze")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path, help="states directory holding <reader>.npz and encoder.npz")
    step.add_argument("residual", choices=sorted(sk.SELF))
    step.add_argument("out", type=Path)
    commands.add_parser("combine").add_argument("results", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "analyze":
        result = analyze(args.pool, args.states, args.residual)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    else:
        print(json.dumps(combine([json.loads(path.read_text()) for path in args.results]), indent=1))


if __name__ == "__main__":
    main()
