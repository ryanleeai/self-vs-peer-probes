"""A nonlinear (MLP) reader of the family-specific failure targets.

Per outer fold, each state is standardized and reduced to principal components fitted on the training fold; an MLP
(penalty chosen by inner cross-validation) and the ridge probe read the same components. ``predict`` runs one target
and reader and saves its out-of-fold predictions; ``summarize`` computes one target's statistics from every reader.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk
from paper.provenance import CROSS, PAIRS, REASONING, self_verdict

COMPONENTS = 1024
HIDDEN = 512
GRID = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
INNER_FOLDS = 3


def components(features: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Standardized features reduced to ``COMPONENTS`` principal components, both fitted on ``train`` only; inputs
    with no more columns than that are only standardized."""
    from sklearn.decomposition import PCA

    mean, scale = features[train].mean(axis=0), features[train].std(axis=0).clip(min=1e-12)
    scaled = (features - mean) / scale
    if features.shape[1] <= COMPONENTS:
        return scaled
    pca = PCA(n_components=COMPONENTS, svd_solver="randomized", random_state=sk.SEED).fit(scaled[train])
    return pca.transform(scaled)


def network(penalty: float):
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(
        hidden_layer_sizes=(HIDDEN,),
        alpha=penalty,
        learning_rate_init=1e-3,
        batch_size=256,
        early_stopping=True,
        validation_fraction=0.1,
        max_iter=200,
        random_state=sk.SEED,
    )


def mlp(
    inputs: np.ndarray, target: np.ndarray, train: np.ndarray, test: np.ndarray, penalties: tuple[float, ...]
) -> tuple[np.ndarray, float, list[float]]:
    """MLP predictions on ``test`` after choosing the penalty by inner cross-validated squared error on ``train``;
    also the chosen penalty and every penalty's inner error, in grid order."""
    from sklearn.model_selection import KFold

    errors = []
    for penalty in penalties:
        losses = []
        for inner_train, inner_test in KFold(INNER_FOLDS, shuffle=True, random_state=sk.SEED).split(train):
            fit = network(penalty).fit(inputs[train[inner_train]], target[train[inner_train]])
            losses.append(np.mean((fit.predict(inputs[train[inner_test]]) - target[train[inner_test]]) ** 2))
        errors.append(float(np.mean(losses)))
    chosen = penalties[int(np.argmin(errors))]
    return network(chosen).fit(inputs[train], target[train]).predict(inputs[test]), chosen, errors


@dataclass(frozen=True)
class OutOfFold:
    """One reader's out-of-fold MLP and ridge predictions, the out-of-fold target, and per fold the chosen penalty
    and every penalty's inner error."""

    truth: np.ndarray
    mlp: np.ndarray
    ridge: np.ndarray
    chosen: list[float]
    errors: list[list[float]]


def out_of_fold(
    target: np.ndarray, controls: np.ndarray, values: np.ndarray, penalties: tuple[float, ...]
) -> OutOfFold:
    from sklearn.model_selection import KFold

    count = len(target)
    truth, mlp_out, ridge_out = np.empty(count), np.empty(count), np.empty(count)
    chosen, errors = [], []
    start = time.monotonic()
    folds = KFold(sk.FOLDS, shuffle=True, random_state=sk.SEED).split(target)
    for number, (train, test) in enumerate(folds, 1):
        fitted = sk.residual(target, controls, train)
        truth[test] = fitted[test]
        inputs = components(values, train)
        mlp_out[test], penalty, inner = mlp(inputs, fitted, train, test, penalties)
        chosen.append(penalty)
        errors.append(inner)
        ridge_out[test] = sk.probe(inputs, fitted, train, test)
        print(f"fold {number}/{sk.FOLDS} done (penalty {penalty:g}), {time.monotonic() - start:.0f} s", flush=True)
    return OutOfFold(truth, mlp_out, ridge_out, chosen, errors)


def reader_values(rows: list[dict], states_dir: Path, reader: str) -> np.ndarray:
    if reader != "encoder":
        return sk.load_states(rows, {reader: states_dir / f"{reader}.npz"})[reader]
    encoder = np.load(states_dir / "encoder.npz")
    if encoder["keys"].tolist() != [row["key"] for row in rows]:
        raise ValueError("encoder vectors cover different problems")
    return encoder["vectors"]


def predict(pool_path: Path, states_dir: Path, residual_name: str, reader: str, out: Path) -> None:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    target, controls = sk.design(rows)[residual_name]
    fold = out_of_fold(target, controls, reader_values(rows, states_dir, reader), GRID)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        residual=residual_name,
        reader=reader,
        penalties=np.asarray(GRID),
        truth=fold.truth,
        mlp=fold.mlp,
        ridge=fold.ridge,
        chosen=np.asarray(fold.chosen),
        errors=np.asarray(fold.errors),
    )


def summarize(paths: list[Path]) -> dict:
    """One target's statistics from every reader's saved predictions, bootstrapped with the main test's seed."""
    from scipy.stats import spearmanr

    saved = {}
    for path in paths:
        with np.load(path) as data:
            saved[str(data["reader"])] = {key: data[key] for key in data.files}
    names = [*REASONING, "encoder"]
    if sorted(saved) != sorted(names):
        raise ValueError(f"expected one file per reader {names}, got {sorted(saved)}")
    residual_name = {str(entry["residual"]) for entry in saved.values()}
    if len(residual_name) != 1:
        raise ValueError(f"files mix targets: {residual_name}")
    truth = saved[names[0]]["truth"]
    if any(not np.array_equal(entry["truth"], truth) for entry in saved.values()):
        raise ValueError("readers' out-of-fold targets differ")
    (residual,) = residual_name
    spearman = {
        kind: {name: float(spearmanr(saved[name][kind], truth).statistic) for name in names}
        for kind in ("mlp", "ridge")
    }
    rng = np.random.default_rng(sk.SEED)
    self_minus = {
        pair: sk.spearman_interval(
            [(saved[PAIRS[pair][residual]]["mlp"], truth), (saved[CROSS[pair][residual]]["mlp"], truth)], rng
        )
        for pair in PAIRS
    }
    return {
        "residual": residual,
        "grid": saved[names[0]]["penalties"].tolist(),
        "spearman": spearman,
        "mlp_minus_ridge": {name: spearman["mlp"][name] - spearman["ridge"][name] for name in names},
        "penalties": {name: saved[name]["chosen"].tolist() for name in names},
        "inner_errors": {name: saved[name]["errors"].tolist() for name in names},
        "self_minus_cross": self_minus,
    }


def at_edge(results: list[dict]) -> bool:
    """Whether any reader chose the grid's largest penalty in any fold, which triggers the registered extension."""
    return any(max(result["grid"]) in chosen for result in results for chosen in result["penalties"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("predict")
    step.add_argument("pool", type=Path)
    step.add_argument("states", type=Path, help="states directory holding <reader>.npz and encoder.npz")
    step.add_argument("residual", choices=sorted(sk.SELF))
    step.add_argument("reader", choices=[*REASONING, "encoder"])
    step.add_argument("out", type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("out", type=Path)
    report.add_argument("predictions", type=Path, nargs="+")
    commands.add_parser("combine").add_argument("results", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args.pool, args.states, args.residual, args.reader, args.out)
        return
    if args.command == "summarize":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summarize(args.predictions), indent=1))
        return
    results = [json.loads(path.read_text()) for path in args.results]
    if sorted(result["residual"] for result in results) != sorted(sk.SELF):
        raise ValueError("the verdict needs exactly one result per target")
    print(
        json.dumps(
            {
                "verdict": self_verdict([r for result in results for r in result["self_minus_cross"].values()]),
                "grid_edge_chosen": at_edge(results),
            }
        )
    )


if __name__ == "__main__":
    main()
