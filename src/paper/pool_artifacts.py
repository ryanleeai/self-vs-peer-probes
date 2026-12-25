"""Is the cross-model signal a difference between the two RL pools rather than the models?

Extends `paper.provenance`: the family-specific targets are residualized, inside each training fold, on problem-side
covariates (set A: provenance plus problem and answer length), and every reader is re-probed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper import provenance as pv
from paper import self_knowledge as sk

LENGTH_BINS = 10
SETS = ("reference", "set_a")
VERDICT_NAMES = {
    "not provenance": "not pool artifacts",
    "mostly provenance": "mostly pool artifacts",
    "partly": "partly",
}


def binned(values: np.ndarray, bins: int) -> np.ndarray:
    """``values`` as a standardized linear column plus one-hot quantile bins (edges from all rows)."""
    values = np.asarray(values, float)
    edges = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    index = np.searchsorted(edges, values, side="right")
    one_hot = np.eye(bins)[index]
    linear = (values - values.mean()) / (values.std() or 1.0)
    return np.column_stack([linear, one_hot])


def problem_covariates(rows: list[dict], answers: list[str], types: list[str]) -> np.ndarray:
    """Set A: provenance features plus log problem length and log normalized answer length."""
    text_length = np.log([len(row["text"]) for row in rows])
    answer_length = np.log1p([len(pv.normalize(answer)) for answer in answers])
    provenance = pv.features([row["dataset"] for row in rows], types)
    return np.hstack([provenance, binned(text_length, LENGTH_BINS), binned(answer_length, LENGTH_BINS)])


def out_of_fold(target: np.ndarray, controls: np.ndarray, covariates: list[np.ndarray], readers: dict) -> dict:
    """The reference truth and one residualized truth per covariate set, each reader's predictions of all of them,
    and each covariate set's own out-of-fold reading of the reference."""
    from sklearn.model_selection import KFold

    count, kinds = len(target), 1 + len(covariates)
    out: dict[str, Any] = {
        "truth": np.empty((count, kinds)),
        "covariate_reader": np.empty((count, len(covariates))),
        "predicted": {name: np.empty((count, kinds)) for name in readers},
    }
    start = time.monotonic()
    for number, (train, test) in enumerate(KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(target), 1):
        fitted = sk.residual(target, controls, train)
        columns = [fitted]
        for k, matrix in enumerate(covariates):
            covariate_fit = sk.probe(matrix, fitted, train, np.arange(count))
            out["covariate_reader"][test, k] = covariate_fit[test]
            columns.append(fitted - covariate_fit)
        truths = np.column_stack(columns)
        out["truth"][test] = truths[test]
        for name, values in readers.items():
            out["predicted"][name][test] = pv.probe_both(values, truths, train, test)
            print(f"fold {number}/{sk.FOLDS} reader {name} done, {time.monotonic() - start:.0f} s", flush=True)
    return out


def analyze(pool_path: Path, states_dir: Path, residual_name: str) -> dict:
    from scipy.stats import spearmanr

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    answers = pv.answers(rows)
    types = pv.merge_rare([pv.answer_type(answer) for answer in answers])
    set_a = problem_covariates(rows, answers, types)
    states = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in (*pv.REASONING, *sk.BASE)})
    encoder = np.load(states_dir / "encoder.npz")
    if encoder["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    readers = {**states, "encoder": encoder["vectors"], "text": sk.text_features(rows)}
    target, controls = sk.design(rows)[residual_name]
    fold = out_of_fold(target, controls, [set_a], readers)
    truth = fold["truth"]
    spearman = {
        kind: {name: float(spearmanr(fold["predicted"][name][:, k], truth[:, k]).statistic) for name in readers}
        for k, kind in enumerate(SETS)
    }
    rng = np.random.default_rng(sk.SEED)
    self_minus = {
        kind: {
            pair: sk.spearman_interval(
                [
                    (fold["predicted"][pv.PAIRS[pair][residual_name]][:, k], truth[:, k]),
                    (fold["predicted"][pv.CROSS[pair][residual_name]][:, k], truth[:, k]),
                ],
                rng,
            )
            for pair in pv.PAIRS
        }
        for k, kind in enumerate(SETS)
        if kind != "reference"
    }
    return {
        "residual": residual_name,
        "problems": len(rows),
        "covariates": {"set_a": int(set_a.shape[1])},
        "covariate_reader": {
            kind: float(spearmanr(fold["covariate_reader"][:, k], truth[:, 0]).statistic)
            for k, kind in enumerate(SETS[1:])
        },
        "spearman": spearman,
        "self_minus_cross": self_minus,
    }


def combine(results: list[dict]) -> dict:
    """The registered verdicts (set A) from the two targets' ``analyze`` results."""
    if sorted(result["residual"] for result in results) != sorted(sk.SELF):
        raise ValueError("the verdicts need exactly one result per target")
    by_name = {result["residual"]: result for result in results}
    shared = pv.shared_verdict(
        {name: result["spearman"]["reference"] for name, result in by_name.items()},
        {name: result["spearman"]["set_a"] for name, result in by_name.items()},
    )
    return {
        "shared": VERDICT_NAMES[shared],
        "self": pv.self_verdict([r for result in results for r in result["self_minus_cross"]["set_a"].values()]),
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
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(analyze(args.pool, args.states, args.residual), indent=1))
        return
    print(json.dumps(combine([json.loads(path.read_text()) for path in args.results]), indent=1))


if __name__ == "__main__":
    main()
