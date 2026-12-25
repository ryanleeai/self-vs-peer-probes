"""The ridge penalties chosen by the main test's probes.

The fits are those of ``self_knowledge.transfer``: the same folds, residuals, readers and ``self_knowledge.ridge``
pipeline. Each reader's out-of-fold Spearman is compared with the main test's saved result to show that the recorded
penalties belong to the same fits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

TOLERANCE = 1e-6
READERS = (*sk.ANCESTORS, *sk.CHALLENGE)


def at_edge(penalties: dict[str, list[float]]) -> list[str]:
    """Reasoning-model readers that chose the smallest or largest penalty of the grid in any fold."""
    ends = (sk.ALPHAS[0], sk.ALPHAS[-1])
    return sorted(reader for reader in READERS if any(np.isclose(value, ends).any() for value in penalties[reader]))


def mismatches(spearman: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    """Readers whose Spearman differs from the main test's by more than ``TOLERANCE``, with the difference."""
    if spearman.keys() != reference.keys():
        raise ValueError(f"readers differ: {sorted(spearman)} against {sorted(reference)}")
    differences = {reader: spearman[reader] - reference[reader] for reader in spearman}
    return {reader: value for reader, value in differences.items() if abs(value) > TOLERANCE}


def fits(
    readers: dict, target: np.ndarray, controls: np.ndarray, alphas: np.ndarray = sk.ALPHAS
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Each reader's out-of-fold Spearman and chosen penalty per fold, on the main test's folds and residuals."""
    from scipy.stats import spearmanr
    from sklearn.model_selection import KFold

    truth = np.empty(len(target))
    predicted = {name: np.empty(len(target)) for name in readers}
    penalties: dict[str, list[float]] = {name: [] for name in readers}
    for train, test in KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(target):
        fitted = sk.residual(target, controls, train)
        truth[test] = fitted[test]
        for name, x in readers.items():
            model = sk.ridge(x, alphas)
            model.fit(x[train], fitted[train])
            predicted[name][test] = model.predict(x[test])
            penalties[name].append(float(model[-1].alpha_))
    spearman = {name: float(spearmanr(predicted[name], truth).statistic) for name in readers}
    return spearman, penalties


def run(pool_path: Path, states: dict[str, Path], residual_name: str, reference: dict) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = sk.load_states(rows, states)
    readers = {**{name: features[name] for name in READERS}, "text": sk.text_features(rows)}
    target, controls = sk.design(rows)[residual_name]
    spearman, penalties = fits(readers, target, controls)
    return {
        "residual": residual_name,
        "grid": sk.ALPHAS.tolist(),
        "penalties": penalties,
        "spearman": spearman,
        "mismatches": mismatches(spearman, reference["spearman"]),
        "at_edge": at_edge(penalties),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("states", type=Path, help="directory holding <reader>.npz for the six reasoning models")
    parser.add_argument("residual", choices=sorted(sk.SELF))
    parser.add_argument("reference", type=Path, help="the main test's transfer result for this residual")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if reference["residual"] != args.residual:
        raise ValueError(f"the reference is for the {reference['residual']} residual")
    paths = {reader: args.states / f"{reader}.npz" for reader in READERS}
    result = run(args.pool, paths, args.residual, reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({key: result[key] for key in ("residual", "mismatches", "at_edge")}))


if __name__ == "__main__":
    main()
