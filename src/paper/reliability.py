"""Split-half reliability of the family-specific failure targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

SPLITS = 20


def split_rows(rows: list[dict], rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """Two half-sample copies of the pool: each column's successes split hypergeometrically. Olmo columns keep
    per-row sample sizes; R1 columns have ``sk.R1_SAMPLES`` each and split evenly."""
    first, second = [], []
    for row in rows:
        a, b = {"key": row["key"]}, {"key": row["key"]}
        for column in ("dpo", "sft"):
            correct, samples = row[column]
            half = samples // 2
            drawn = int(rng.hypergeometric(correct, samples - correct, half))
            a[column], b[column] = [drawn, half], [correct - drawn, samples - half]
        half = sk.R1_SAMPLES // 2
        r1_drawn = [int(rng.hypergeometric(k, sk.R1_SAMPLES - k, half)) for k in row["r1"]]
        a["r1"], b["r1"] = r1_drawn, [k - d for k, d in zip(row["r1"], r1_drawn, strict=True)]
        first.append(a)
        second.append(b)
    return first, second


def cross_fitted(rows: list[dict], r1_samples: int) -> dict[str, np.ndarray]:
    """Each residual, out of fold, built as the readers' targets are."""
    from sklearn.model_selection import KFold

    out = {}
    for name, (target, controls) in sk.design(rows, r1_samples).items():
        truth = np.empty(len(target))
        for train, test in KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(target):
            truth[test] = sk.residual(target, controls, train)[test]
        out[name] = truth
    return out


def step_up(half: float) -> float:
    """Spearman–Brown reliability at full length from a split-half correlation."""
    return 2 * half / (1 + half)


def run(pool_path: Path) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    rng = np.random.default_rng(sk.SEED)
    halves: dict[str, list[float]] = {"olmo": [], "r1": []}
    for split in range(SPLITS):
        first, second = split_rows(rows, rng)
        a, b = cross_fitted(first, sk.R1_SAMPLES // 2), cross_fitted(second, sk.R1_SAMPLES // 2)
        for name in halves:
            halves[name].append(float(spearmanr(a[name], b[name]).statistic))
        print(split, {name: values[-1] for name, values in halves.items()}, flush=True)
    result = {}
    for name, values in halves.items():
        reliability = [step_up(value) for value in values]
        result[name] = {
            "split_half": {"median": float(np.median(values)), "interval": np.percentile(values, [2.5, 97.5]).tolist()},
            "reliability": float(np.median(reliability)),
            "ceiling": float(np.sqrt(np.median(reliability))),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = run(args.pool)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
