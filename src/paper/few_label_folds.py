"""The few-label statistic S on five folds and five runs, with a problem bootstrap.

``predict`` fits one run's probes (CPU, one process per run) and saves every draw's test predictions; with
``--smallest`` it fits only n = 10. ``summarize`` reads the five main runs, applies the reproduction gate and the
registered criteria, and bootstraps problems and draws. ``smallest`` does the same for the five n = 10 runs, gated
against the main runs.
Spearman arrays are indexed ``[..., residual, reader]`` in the order of ``RESIDUALS`` and ``READERS``; the self
reader of residual ``i`` is reader ``i``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper import self_knowledge as sk

READERS = ("olmo-think", "skywork")
RESIDUALS = ("olmo", "r1")
BUDGETS = (25, 50, 100, 200, 400, 1600, 6400)
SMALLEST = (10,)
FULL = 6400
DRAWS = 50
RUNS = 5
MARGIN = 0.03
# The main test's per-target self − cross, reproduced by run 0 at n = 6400.
GATE = (0.006, 0.013)
# Largest absolute difference allowed between an n = 10 run's residuals and its main run's.
RESIDUAL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Fold:
    """One fold's test problems (indices into the pool), both residuals on them, and each budget's predictions with
    shape ``(draws, residual, reader, test problems)``."""

    test: np.ndarray
    truth: np.ndarray
    predictions: dict[int, np.ndarray]


def spearman(predictions: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Spearman of ``predictions[..., i, j, :]`` with ``truth[i, :]``, ties at their average rank as in scipy."""
    from scipy.stats import rankdata

    def standardized(values: np.ndarray) -> np.ndarray:
        ranks = rankdata(values, axis=-1)
        ranks -= ranks.mean(axis=-1, keepdims=True)
        norms = np.linalg.norm(ranks, axis=-1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("constant predictions or residuals: Spearman is undefined")
        return ranks / norms

    return np.einsum("...ijm,im->...ij", standardized(predictions), standardized(truth))


def per_target(rho: np.ndarray) -> np.ndarray:
    """Self minus cross on each residual, from Spearman indexed ``[..., residual, reader]``."""
    return np.stack([rho[..., 0, 0] - rho[..., 0, 1], rho[..., 1, 1] - rho[..., 1, 0]], axis=-1)


def share(rho: np.ndarray) -> np.ndarray:
    """S as a share of the mean of the four reader–residual Spearman values."""
    return per_target(rho).mean(axis=-1) / rho.mean(axis=(-2, -1))


def fold_rho(fold: Fold, budget: int, index: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """Spearman on the fold's test problems at ``index``, averaged over the draws at ``pick``."""
    predictions = fold.predictions[budget][pick]
    return spearman(predictions[..., index], fold.truth[:, index]).mean(axis=0)


def values(
    runs: list[list[Fold]], budgets: tuple[int, ...], counts: np.ndarray, pick: Callable[[int], np.ndarray]
) -> np.ndarray:
    """Per-run, per-budget Spearman, shape ``(runs, budgets, residual, reader)``: each fold's test problems repeated
    ``counts`` times, draws chosen by ``pick``, averaged over draws and then folds."""
    out = np.empty((len(runs), len(budgets), len(RESIDUALS), len(READERS)))
    for r, folds in enumerate(runs):
        per_fold = []
        for fold in folds:
            index = np.repeat(np.arange(len(fold.test)), counts[fold.test])
            per_fold.append([fold_rho(fold, budget, index, pick(len(fold.predictions[budget]))) for budget in budgets])
        out[r] = np.mean(per_fold, axis=0)
    return out


def point(runs: list[list[Fold]], budgets: tuple[int, ...]) -> np.ndarray:
    problems = sum(len(fold.test) for fold in runs[0])
    return values(runs, budgets, np.ones(problems, int), np.arange)


def replicate(runs: list[list[Fold]], budgets: tuple[int, ...], seed: np.random.SeedSequence) -> np.ndarray:
    """One bootstrap replicate: problems resampled once for every run and fold, then draws per run, fold and budget.
    The problem resample is drawn first, so a seed gives the same problem resample for any set of budgets."""
    rng = np.random.default_rng(seed)
    problems = sum(len(fold.test) for fold in runs[0])
    counts = np.bincount(rng.integers(0, problems, problems), minlength=problems)
    return values(runs, budgets, counts, lambda draws: rng.integers(0, draws, draws))


def pooled_full(folds: list[Fold]) -> np.ndarray:
    """Per-target self − cross of the out-of-fold predictions at n = 6400 pooled across folds, as in the main test."""
    predictions = np.concatenate([fold.predictions[FULL][0] for fold in folds], axis=-1)
    truth = np.concatenate([fold.truth for fold in folds], axis=-1)
    return per_target(spearman(predictions, truth))


def gate_holds(pooled: np.ndarray) -> bool:
    return [round(float(value), 3) for value in pooled] == list(GATE)


def same_folds(smallest: list[Fold], main: list[Fold]) -> bool:
    """The n = 10 gate for one run: the main run's test problems, and residuals within ``RESIDUAL_TOLERANCE``."""
    return all(
        np.array_equal(a.test, r.test) and float(np.max(np.abs(a.truth - r.truth))) <= RESIDUAL_TOLERANCE
        for a, r in zip(smallest, main, strict=True)
    )


def verdicts(interval: list[float]) -> list[str]:
    out = []
    if interval[0] > 0:
        out.append("detected")
    if interval[1] <= MARGIN:
        out.append("equivalent")
    return out


def reading(by_budget: dict[int, dict]) -> str:
    """The registered reading for the abstract, over the budgets below the full training set."""
    if any("detected" in by_budget[budget]["verdicts"] for budget in BUDGETS if budget < FULL):
        return "detected at some budget: the abstract reports S and its interval as measured"
    return "not distinguishable from zero at any budget"


def readable(rho_intervals: np.ndarray) -> bool:
    """Every reader–residual mean Spearman has a lower bound above 0; intervals are ``[bound, residual, reader]``."""
    return bool(np.all(rho_intervals[0] > 0))


def smallest_reading(is_readable: bool, budget_verdicts: list[str]) -> str:
    if not is_readable:
        return "not readable: probes trained on 10 problems do not predict the targets; the range stays 25-1,600"
    if "equivalent" in budget_verdicts:
        return "readable and equivalent: the few-label range extends to 10 problems"
    return "readable, not equivalent: S at 10 is reported as measured, without claiming the result holds there"


def draw_only(fold: Fold, budget: int) -> dict:
    """S on one fold by the draw-only method: the mean over draws ± 1.96 sd/√draws, test problems fixed."""
    s = per_target(spearman(fold.predictions[budget], fold.truth)).mean(axis=-1)
    half = 1.96 * float(s.std(ddof=1)) / np.sqrt(len(s)) if len(s) > 1 else 0.0
    return {"s": float(s.mean()), "interval": [float(s.mean()) - half, float(s.mean()) + half]}


def percentile(samples: np.ndarray) -> list:
    return np.moveaxis(np.percentile(samples, [2.5, 97.5], axis=0), 0, -1).tolist()


def predict(pool_path: Path, states_dir: Path, run: int, out: Path, budgets: tuple[int, ...]) -> None:
    from sklearn.model_selection import KFold

    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    features = sk.load_states(rows, {name: states_dir / f"{name}.npz" for name in READERS})
    design = sk.design(rows)
    start = time.perf_counter()
    splits = list(KFold(sk.FOLDS, shuffle=True, random_state=run).split(np.arange(len(rows))))
    tests = np.stack([test for _, test in splits])
    small = [budget for budget in budgets if budget != FULL]
    truths = np.empty((sk.FOLDS, len(RESIDUALS), tests.shape[1]))
    drawn = np.empty((sk.FOLDS, len(small), DRAWS, len(RESIDUALS), len(READERS), tests.shape[1]))
    full = np.empty((sk.FOLDS, 1, len(RESIDUALS), len(READERS), tests.shape[1]))
    for fold, (train, test) in enumerate(splits):
        if len(train) != FULL:
            raise ValueError(f"fold {fold} trains on {len(train)} problems, not {FULL}")
        fitted = np.stack([sk.residual(*design[name], train) for name in RESIDUALS])
        truths[fold] = fitted[:, test]
        for b, budget in enumerate(budgets):
            rng = np.random.default_rng((run, fold, budget))
            draws = [train] if budget == FULL else [rng.choice(train, budget, replace=False) for _ in range(DRAWS)]
            target = full[fold] if budget == FULL else drawn[fold, small.index(budget)]
            for d, chosen in enumerate(draws):
                for i in range(len(RESIDUALS)):
                    for j, reader in enumerate(READERS):
                        target[d, i, j] = sk.probe(features[reader], fitted[i], chosen, test)
            elapsed = (time.perf_counter() - start) / 60
            done = fold * len(budgets) + b + 1
            units = sk.FOLDS * len(budgets)
            print(f"run {run}: {done}/{units} (fold {fold}, n {budget}) at {elapsed:.1f} min", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if FULL in budgets:
        np.savez(out, tests=tests, truths=truths, drawn=drawn, full=full)
    else:
        np.savez(out, tests=tests, truths=truths, drawn=drawn)


def load(path: Path, budgets: tuple[int, ...]) -> list[Fold]:
    """One run's folds as views of its saved arrays. Each array is read once: indexing an ``NpzFile`` re-reads the
    whole array, and every view would keep its own copy alive."""
    small = [budget for budget in budgets if budget != FULL]
    with np.load(path) as saved:
        tests, truths, drawn = (saved[key] for key in ("tests", "truths", "drawn"))
        full = saved["full"] if FULL in budgets else None
    if drawn.shape[1] != len(small):
        raise ValueError(f"{path} holds {drawn.shape[1]} drawn budgets, not the {len(small)} of {budgets}")
    folds = []
    for fold in range(sk.FOLDS):
        predictions = {budget: drawn[fold, b] for b, budget in enumerate(small)}
        if full is not None:
            predictions[FULL] = full[fold]
        folds.append(Fold(test=tests[fold], truth=truths[fold], predictions=predictions))
    return folds


_RUNS: list[list[Fold]] = []
_BUDGETS: list[tuple[int, ...]] = []


def _start(paths: list[Path], budgets: tuple[int, ...]) -> None:
    _RUNS.extend(load(path, budgets) for path in paths)
    _BUDGETS.append(budgets)


def _replicate(seed: np.random.SeedSequence) -> np.ndarray:
    return replicate(_RUNS, _BUDGETS[0], seed)


def bootstrap(paths: list[Path], budgets: tuple[int, ...]) -> np.ndarray:
    """Spearman per replicate, shape ``(replicates, runs, budgets, residual, reader)``."""
    seeds = np.random.SeedSequence(sk.SEED).spawn(sk.BOOTSTRAPS)
    with ProcessPoolExecutor(os.process_cpu_count(), initializer=_start, initargs=(paths, budgets)) as pool:
        return np.stack(list(pool.map(_replicate, seeds, chunksize=8)))


def budget_summary(observed: np.ndarray, samples: np.ndarray, b: int) -> dict:
    """S, per-target and per-run values with intervals at budget index ``b``, from Spearman arrays."""
    targets = per_target(observed[:, b])
    target_samples = per_target(samples[:, :, b])
    interval = np.percentile(target_samples.mean(axis=(1, 2)), [2.5, 97.5]).tolist()
    return {
        "s": float(targets.mean()),
        "interval": interval,
        "verdicts": verdicts(interval),
        "per_target": targets.mean(axis=0).tolist(),
        "per_target_intervals": percentile(target_samples.mean(axis=1)),
        "per_run": targets.mean(axis=1).tolist(),
        "per_run_intervals": percentile(target_samples.mean(axis=2)),
    }


def summarize(paths: list[Path]) -> dict:
    if len(paths) != RUNS:
        raise ValueError(f"expected {RUNS} runs, got {len(paths)}")
    runs = [load(path, BUDGETS) for path in paths]
    pooled = pooled_full(runs[0])
    observed = point(runs, BUDGETS)
    samples = bootstrap(paths, BUDGETS)
    by_budget = {}
    for b, budget in enumerate(BUDGETS):
        by_budget[budget] = budget_summary(observed, samples, b) | {
            "draw_only_run0_fold0": draw_only(runs[0][0], budget)
        }
    return {
        "gate": {"pooled_full_run0": pooled.tolist(), "registered": list(GATE), "holds": gate_holds(pooled)},
        "budgets": by_budget,
        "reading": reading(by_budget),
    }


def smallest(paths: list[Path], main_paths: list[Path]) -> dict:
    if len(paths) != RUNS or len(main_paths) != RUNS:
        raise ValueError(f"expected {RUNS} n = 10 runs and {RUNS} main runs")
    runs = [load(path, SMALLEST) for path in paths]
    main = [load(path, BUDGETS) for path in main_paths]
    gate = [same_folds(a, r) for a, r in zip(runs, main, strict=True)]
    observed = point(runs, SMALLEST)
    samples = bootstrap(paths, SMALLEST)
    rho_intervals = np.percentile(samples[:, :, 0].mean(axis=1), [2.5, 97.5], axis=0)
    is_readable = readable(rho_intervals)
    summary = budget_summary(observed, samples, 0)
    comparison_rho = point(main, BUDGETS).mean(axis=0)
    comparison = {
        str(budget): {"spearman": comparison_rho[b].tolist(), "share": float(share(comparison_rho[b]))}
        for b, budget in enumerate(BUDGETS)
    }
    rho = observed[:, 0].mean(axis=0)
    return {
        "gate": {"per_run": gate, "holds": all(gate)},
        "budget": SMALLEST[0],
        "spearman": rho.tolist(),
        "spearman_intervals": np.moveaxis(rho_intervals, 0, -1).tolist(),
        "readable": is_readable,
        "share": float(share(rho)),
        **summary,
        "comparison": comparison,
        "reading": smallest_reading(is_readable, summary["verdicts"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("predict")
    fit.add_argument("pool", type=Path)
    fit.add_argument("states", type=Path)
    fit.add_argument("run", type=int, choices=range(RUNS))
    fit.add_argument("out", type=Path)
    fit.add_argument("--smallest", action="store_true", help="fit only n = 10")
    report = commands.add_parser("summarize")
    report.add_argument("out", type=Path)
    report.add_argument("runs", type=Path, nargs=RUNS)
    ten = commands.add_parser("smallest")
    ten.add_argument("out", type=Path)
    ten.add_argument("--runs", type=Path, nargs=RUNS, required=True)
    ten.add_argument("--main", type=Path, nargs=RUNS, required=True)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args.pool, args.states, args.run, args.out, SMALLEST if args.smallest else BUDGETS)
        return
    if args.command == "summarize":
        result = summarize(args.runs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(json.dumps({"gate": result["gate"], "reading": result["reading"]}))
        return
    result = smallest(args.runs, args.main)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ("gate", "readable", "s", "interval", "verdicts", "reading")}))


if __name__ == "__main__":
    main()
