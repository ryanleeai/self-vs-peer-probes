"""A base, non-reasoning language model as a reader of the family-specific failure targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

BASE = "olmo-base"
READERS = (*sk.ANCESTORS, *sk.CHALLENGE)
AS_WELL = 0.03
MEDIAN_MORE = 0.05


def verdict(base: dict[str, float], states: dict[str, dict[str, float]], minus: dict[str, dict]) -> str:
    """Registered criteria; arguments keyed by residual. ``minus[residual][reader]`` is that reasoning-model reader
    minus the base reader, with ``difference`` and ``difference_interval``."""
    medians = {name: float(np.median(list(values.values()))) for name, values in states.items()}
    if all(base[name] >= medians[name] - AS_WELL for name in base):
        return "base model reads as well"
    adds = all(medians[name] - base[name] >= MEDIAN_MORE for name in base) and all(
        result["difference_interval"][0] > 0 for name in minus for result in minus[name].values()
    )
    return "reasoning post-training adds" if adds else "in between"


def analyze(pool_path: Path, states_dir: Path) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in (*READERS, BASE)})
    readers = {**features, "text": sk.text_features(rows)}
    result: dict = {"base": sk.MODELS[BASE]}
    base, state_values, minus = {}, {}, {}
    for name, (target, controls) in sk.design(rows).items():
        truth, predicted = sk.out_of_fold(target, controls, readers)
        rng = np.random.default_rng(sk.SEED)
        spearman = {reader: float(spearmanr(predicted[reader], truth).statistic) for reader in readers}
        base[name] = spearman[BASE]
        state_values[name] = {reader: spearman[reader] for reader in READERS}
        minus[name] = {
            reader: sk.spearman_interval([(predicted[reader], truth), (predicted[BASE], truth)], rng)
            for reader in READERS
        }
        base_minus_text = sk.spearman_interval([(predicted[BASE], truth), (predicted["text"], truth)], rng)
        result[name] = {"spearman": spearman, "minus_base": minus[name], "base_minus_text": base_minus_text}
    result["verdict"] = verdict(base, state_values, minus)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(args.pool, args.states)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(result["verdict"])


if __name__ == "__main__":
    main()
