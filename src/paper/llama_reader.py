"""A Llama-based reasoning model (DeepSeek-R1-Distill-Llama-8B) as a reader of the family-specific failure targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk
from paper.base_reader import AS_WELL, MEDIAN_MORE

LLAMA = "llama"
READERS = (*sk.ANCESTORS, *sk.CHALLENGE)
DATA_ADVANTAGE = 0.05
NO_ADVANTAGE = 0.03


def reader_verdict(llama: dict[str, float], states: dict[str, dict[str, float]], minus: dict[str, dict]) -> str:
    """Criterion 1; arguments keyed by residual. ``minus[residual][reader]`` is that reasoning-model reader minus the
    Llama reader, with ``difference`` and ``difference_interval``."""
    medians = {name: float(np.median(list(values.values()))) for name, values in states.items()}
    if all(llama[name] >= medians[name] - AS_WELL for name in llama):
        return "reads as well"
    less = all(medians[name] - llama[name] >= MEDIAN_MORE for name in llama) and all(
        result["difference_interval"][0] > 0 for name in minus for result in minus[name].values()
    )
    return "reads less" if less else "in between"


def data_verdict(llama_minus_cross: dict) -> str:
    """Criterion 2, on the R1 residual: the Llama reader minus that residual's cross reader."""
    low, high = llama_minus_cross["difference_interval"]
    if llama_minus_cross["difference"] >= DATA_ADVANTAGE and low > 0:
        return "shared data carries family signal"
    return "no data advantage" if high <= NO_ADVANTAGE else "inconclusive"


def analyze(pool_path: Path, states_dir: Path) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in (*READERS, LLAMA)})
    readers = {**features, "text": sk.text_features(rows)}
    result: dict = {"llama": sk.MODELS[LLAMA]}
    llama, state_values, minus = {}, {}, {}
    for name, (target, controls) in sk.design(rows).items():
        truth, predicted = sk.out_of_fold(target, controls, readers)
        rng = np.random.default_rng(sk.SEED)
        spearman = {reader: float(spearmanr(predicted[reader], truth).statistic) for reader in readers}
        llama[name] = spearman[LLAMA]
        state_values[name] = {reader: spearman[reader] for reader in READERS}
        minus[name] = {
            reader: sk.spearman_interval([(predicted[reader], truth), (predicted[LLAMA], truth)], rng)
            for reader in READERS
        }
        llama_minus = {
            other: sk.spearman_interval([(predicted[LLAMA], truth), (predicted[other], truth)], rng)
            for other in (*READERS, "text")
        }
        result[name] = {"spearman": spearman, "minus_llama": minus[name], "llama_minus": llama_minus}
    result["reader_verdict"] = reader_verdict(llama, state_values, minus)
    result["data_verdict"] = data_verdict(result["r1"]["llama_minus"][sk.CROSS["r1"]])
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
    print(result["reader_verdict"], "|", result["data_verdict"])


if __name__ == "__main__":
    main()
