"""The main test's self-minus-cross averaged over both targets, with a paired problem bootstrap.

Pool, residuals, folds and probes are those of ``paper.self_knowledge`` (``design`` and ``out_of_fold``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

# The registered per-target point estimates this computation must reproduce (rounded to three decimals).
REGISTERED = {"olmo": 0.006, "r1": 0.013}
MARGIN = 0.03


def paired_mean_difference(
    targets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], rng: np.random.Generator, bootstraps: int
) -> dict:
    """For each target's (self prediction, cross prediction, truth), Spearman(self) − Spearman(cross), and their mean.

    Every bootstrap replicate draws one set of problem indices and applies it to all targets, which share problems.
    """
    from scipy.stats import spearmanr

    names = list(targets)
    count = len(next(iter(targets.values()))[2])
    if any(len(truth) != count for _, _, truth in targets.values()):
        raise ValueError("the targets must cover the same problems")

    def differences(index: np.ndarray) -> list[float]:
        return [
            float(spearmanr(own[index], truth[index]).statistic - spearmanr(cross[index], truth[index]).statistic)
            for own, cross, truth in targets.values()
        ]

    observed = differences(np.arange(count))
    rows = []
    start = time.monotonic()
    for draw in range(1, bootstraps + 1):
        rows.append(differences(rng.integers(0, count, count)))
        if draw % 250 == 0:
            print(f"bootstrap {draw}/{bootstraps}, {time.monotonic() - start:.0f} s", file=sys.stderr, flush=True)
    draws = np.asarray(rows)
    means = draws.mean(axis=1)
    return {
        "per_target": {
            name: {"difference": observed[i], "interval": np.percentile(draws[:, i], [2.5, 97.5]).tolist()}
            for i, name in enumerate(names)
        },
        "mean": float(np.mean(observed)),
        "mean_interval": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def reproduced(result: dict) -> bool:
    """Whether every per-target point estimate equals its registered value at three decimals."""
    return all(round(result["per_target"][name]["difference"], 3) == value for name, value in REGISTERED.items())


def run(pool_path: Path, states: Path) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = sk.load_states(rows, {name: states / f"{name}.npz" for name in ("olmo-think", "skywork")})
    targets = {}
    start = time.monotonic()
    for name, (target, controls) in sk.design(rows).items():
        readers = {"self": features[sk.SELF[name]], "cross": features[sk.CROSS[name]]}
        truth, predicted = sk.out_of_fold(target, controls, readers)
        targets[name] = (predicted["self"], predicted["cross"], truth)
        print(f"target {name} fitted, {time.monotonic() - start:.0f} s", file=sys.stderr, flush=True)
    result = paired_mean_difference(targets, np.random.default_rng(sk.SEED), sk.BOOTSTRAPS)
    low, high = result["mean_interval"]
    result |= {
        "problems": len(rows),
        "reproduced": reproduced(result),
        "equivalent": high <= MARGIN,
        "detected": low > 0,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("states", type=Path, help="directory holding olmo-think.npz and skywork.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = run(args.pool, args.states)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
