"""Planted-signal power check of the self-versus-cross test.

A component that only the self reader's state carries (a random direction of it, minus what the cross reader's state
predicts out of fold) is added to the target column at several strengths; the main test's pipeline then measures
self minus cross on every planted target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk
from paper.provenance import probe_both

STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.30)
REPLICATES = 10
MARGIN = 0.03
DETECTION = 0.8
FALSE_EQUIVALENCE = 0.05


def unique_components(own: np.ndarray, other: np.ndarray, replicates: int = REPLICATES) -> np.ndarray:
    """Columns z_r: a random direction (seed r) of ``own``'s standardized state, minus its out-of-fold ridge
    prediction from ``other``'s state, standardized."""
    from sklearn.model_selection import KFold

    scaled = (own - own.mean(axis=0)) / own.std(axis=0).clip(min=1e-12)
    directions = np.column_stack(
        [
            (lambda w: w / np.linalg.norm(w))(np.random.default_rng(r).normal(size=own.shape[1]))
            for r in range(replicates)
        ]
    )
    raw = scaled @ directions
    predicted = np.empty_like(raw)
    for train, test in KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(raw):
        predicted[test] = probe_both(other, raw, train, test)
    left = raw - predicted
    return (left - left.mean(axis=0)) / left.std(axis=0)


def planted_targets(target: np.ndarray, components: np.ndarray) -> tuple[np.ndarray, list[tuple[float, int]]]:
    """The unplanted target, then target + beta * sd(target) * z_r for every strength and replicate."""
    columns, labels = [target], [(0.0, -1)]
    scale = target.std()
    for beta in STRENGTHS:
        for r in range(components.shape[1]):
            columns.append(target + beta * scale * components[:, r])
            labels.append((beta, r))
    return np.column_stack(columns), labels


def out_of_fold(targets: np.ndarray, controls: np.ndarray, readers: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``self_knowledge.out_of_fold`` for many target columns at once."""
    from sklearn.model_selection import KFold

    truth = np.empty_like(targets)
    predicted = {name: np.empty_like(targets) for name in readers}
    for train, test in KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(targets):
        fitted = np.column_stack([sk.residual(targets[:, c], controls, train) for c in range(targets.shape[1])])
        truth[test] = fitted[test]
        for name, values in readers.items():
            predicted[name][test] = probe_both(values, fitted, train, test)
    return truth, predicted


def summarize(results: list[dict], labels: list[tuple[float, int]]) -> dict:
    """Per strength: mean self minus cross, detection rate and false-equivalence rate over replicates."""
    out = {}
    for beta in STRENGTHS:
        chosen = [res for res, (b, _) in zip(results, labels, strict=True) if b == beta]
        out[str(beta)] = {
            "mean_difference": float(np.mean([r["difference"] for r in chosen])),
            "detection": float(np.mean([r["difference_interval"][0] > 0 for r in chosen])),
            "false_equivalence": float(np.mean([r["difference_interval"][1] <= MARGIN for r in chosen])),
        }
    return out


def powered(summary: dict) -> bool:
    """For one target: every strength with mean self minus cross >= MARGIN meets both rates."""
    return all(
        row["detection"] >= DETECTION and row["false_equivalence"] <= FALSE_EQUIVALENCE
        for row in summary.values()
        if row["mean_difference"] >= MARGIN
    )


def verdict(summaries: dict[str, dict]) -> str:
    return "powered at the margin" if all(powered(summary) for summary in summaries.values()) else "underpowered"


def analyze(pool_path: Path, states_dir: Path, residual_name: str) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    mine, theirs = sk.SELF[residual_name], sk.CROSS[residual_name]
    states = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in (mine, theirs)})
    target, controls = sk.design(rows)[residual_name]
    components = unique_components(states[mine], states[theirs])
    targets, labels = planted_targets(target, components)
    truth, predicted = out_of_fold(targets, controls, states)
    rng = np.random.default_rng(sk.SEED)
    results = [
        sk.spearman_interval([(predicted[mine][:, c], truth[:, c]), (predicted[theirs][:, c], truth[:, c])], rng)
        for c in range(targets.shape[1])
    ]
    return {
        "residual": residual_name,
        "self": mine,
        "cross": theirs,
        "unplanted": results[0],
        "planted": [{"beta": b, "replicate": r, **res} for res, (b, r) in zip(results[1:], labels[1:], strict=True)],
        "summary": summarize(results[1:], labels[1:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("analyze")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path, help="states directory holding <reader>.npz")
    step.add_argument("residual", choices=sorted(sk.SELF))
    step.add_argument("out", type=Path)
    commands.add_parser("combine").add_argument("results", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "analyze":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(analyze(args.pool, args.states, args.residual), indent=1))
        return
    results = [json.loads(path.read_text()) for path in args.results]
    print(verdict({result["residual"]: result["summary"] for result in results}))


if __name__ == "__main__":
    main()
