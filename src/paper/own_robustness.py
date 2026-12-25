"""Is an evaluated checkpoint's own robustness label read better by its own states?

Constructed robustness label for one sampled checkpoint (Skywork-OR1-Math-7B).
An external generation runner (``pool_solve.py``) writes the records: the base arm keyed by problem, the perturbed
arms keyed ``<problem key>#<kind>``, each with ``correct`` of ``samples``. ``pool_perturb.py`` writes the
variants. ``select`` picks the M problems whose perturbed arms run; ``run`` scores them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper.self_knowledge import ANCESTORS, CHALLENGE, FOLDS, SEED, probe, spearman_interval, text_features

SAMPLES = 8
ELIGIBLE = 5
ROBUST = 0.10
NON_ROBUST = 0.25
KINDS = ("typo", "rephrase", "distract")
ARMS = len(KINDS)
STEP = 50
NOISE_DRAWS = 1000
SELF_READER = "skywork"
CROSS_READER = "olmo-think"
ADVANTAGE = 0.05
NULL_UPPER = 0.03


def read_records(paths: list[Path]) -> list[dict]:
    """Records from each file in the order given, which is the blocks' order."""
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    if any(row["samples"] != SAMPLES for row in rows):
        raise ValueError(f"every record must hold {SAMPLES} samples")
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("a problem appears in more than one record")
    return rows


def eligible(base: list[dict]) -> list[str]:
    """Keys of problems solved in at least ``ELIGIBLE`` of ``SAMPLES`` base samples, in record order."""
    return [row["key"] for row in base if row["correct"] >= ELIGIBLE]


def size(available: int, seconds_left: float, seconds_per_problem: list[float]) -> int:
    """The largest multiple of ``STEP`` (at most ``available``) whose ``ARMS`` arms fit in ``seconds_left``, with the
    hosts sampling in parallel at ``seconds_per_problem`` each."""
    capacity = seconds_left * sum(1 / seconds for seconds in seconds_per_problem) / ARMS
    return int(min(available, capacity) // STEP * STEP)


def select(base: list[dict], variants: list[dict], seconds_left: float, seconds_per_problem: list[float]) -> list[str]:
    """The first M eligible problems, in record order, that have all ``KINDS`` variants."""
    kinds: dict[str, set[str]] = {}
    for row in variants:
        key, kind = row["key"].rsplit("#", 1)
        kinds.setdefault(key, set()).add(kind)
    ready = [key for key in eligible(base) if kinds.get(key) == set(KINDS)]
    return ready[: size(len(ready), seconds_left, seconds_per_problem)]


def max_drop(base: np.ndarray, arms: np.ndarray) -> np.ndarray:
    """Base accuracy minus the lowest perturbed accuracy; ``base`` is (n,) and ``arms`` (n, ARMS), both in correct
    counts of ``SAMPLES``."""
    return (base - arms.min(axis=1)) / SAMPLES


def labels(drop: np.ndarray) -> np.ndarray:
    """1 for non-robust (drop at least ``NON_ROBUST``), 0 for robust (at most ``ROBUST``), NaN in between."""
    out = np.full(len(drop), np.nan)
    out[drop <= ROBUST + 1e-12] = 0.0
    out[drop >= NON_ROBUST - 1e-12] = 1.0
    return out


def _compare(drop: np.ndarray, null: np.ndarray) -> dict:
    """Observed label shares and mean max_drop against the same statistics over null draws (draws × problems)."""

    def shares(values: np.ndarray) -> np.ndarray:
        return np.stack([values >= NON_ROBUST - 1e-12, values <= ROBUST + 1e-12, values], axis=-1).mean(axis=-2)

    observed = shares(drop)
    simulated = shares(null)
    names = ("non_robust_share", "robust_share", "mean_max_drop")
    return {
        name: {
            "observed": float(observed[index]),
            "null_median": float(np.median(simulated[:, index])),
            "null_interval": np.percentile(simulated[:, index], [2.5, 97.5]).tolist(),
        }
        for index, name in enumerate(names)
    }


def noise_null(base: np.ndarray, drop: np.ndarray, rng: np.random.Generator) -> dict:
    """Observed label shares and mean max_drop against draws with every arm Bin(SAMPLES, base accuracy)."""
    probabilities = np.broadcast_to(base[:, None] / SAMPLES, (len(base), ARMS))
    draws = rng.binomial(SAMPLES, probabilities, (NOISE_DRAWS, len(base), ARMS))
    return _compare(drop, (base[None, :] - draws.min(axis=2)) / SAMPLES)


def beta_prior(counts: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood beta-binomial prior (a, b) for correct counts of ``SAMPLES`` samples."""
    from scipy.optimize import minimize
    from scipy.special import betaln

    def loss(log_ab: np.ndarray) -> float:
        a, b = np.exp(log_ab)
        return -float(np.sum(betaln(a + counts, b + SAMPLES - counts) - betaln(a, b)))

    fit = minimize(loss, np.zeros(2), method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError(f"beta-binomial fit failed: {fit.message}")
    a, b = np.exp(fit.x)
    return float(a), float(b)


def selection_aware_null(
    base: np.ndarray, drop: np.ndarray, prior: tuple[float, float], rng: np.random.Generator
) -> dict:
    """``noise_null`` with each problem's true rate drawn from its posterior given its base count, so that selecting
    problems on their base count does not shrink the null's drops."""
    a, b = prior
    rates = rng.beta(a + base, b + SAMPLES - base, (NOISE_DRAWS, len(base)))
    draws = rng.binomial(SAMPLES, np.repeat(rates[:, :, None], ARMS, axis=2))
    null = (base[None, :] - draws.min(axis=2)) / SAMPLES
    return _compare(drop, null)


def out_of_fold(target: np.ndarray, readers: dict) -> dict[str, np.ndarray]:
    """Each reader's out-of-fold probe predictions of ``target``."""
    from sklearn.model_selection import KFold

    predicted = {name: np.empty(len(target)) for name in readers}
    for train, test in KFold(FOLDS, shuffle=True, random_state=SEED).split(target):
        for name, features in readers.items():
            predicted[name][test] = probe(features, target, train, test)
    return predicted


def verdict(advantage: dict) -> str:
    low, high = advantage["difference_interval"]
    if advantage["difference"] >= ADVANTAGE and low > 0:
        return "self advantage"
    if low >= -NULL_UPPER and high <= NULL_UPPER:
        return "null supported"
    return "inconclusive"


def evaluate(base: np.ndarray, arms: np.ndarray, readers: dict) -> dict:
    """The check's statistics from base and perturbed correct counts and the readers' features (rows aligned)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    drop = max_drop(base, arms)
    clear = labels(drop)
    predicted = out_of_fold(drop, readers)
    rng = np.random.default_rng(SEED)
    advantage = spearman_interval([(predicted[SELF_READER], drop), (predicted[CROSS_READER], drop)], rng)
    shown = ~np.isnan(clear)
    return {
        "problems": len(drop),
        "labels": {
            "robust": int((clear == 0).sum()),
            "non_robust": int((clear == 1).sum()),
            "filtered": int((~shown).sum()),
        },
        "self_advantage": advantage,
        "verdict": verdict(advantage),
        "self_minus": {
            other: spearman_interval([(predicted[SELF_READER], drop), (predicted[other], drop)], rng)["difference"]
            for other in readers
            if other != SELF_READER
        },
        "spearman": {name: float(spearmanr(values, drop).statistic) for name, values in predicted.items()},
        "auroc": {
            name: float(roc_auc_score(clear[shown], values[shown])) if len(set(clear[shown])) == 2 else None
            for name, values in predicted.items()
        },
        "drop_vs_base": float(spearmanr(drop, base).statistic),
        "noise_null": noise_null(base, drop, np.random.default_rng(SEED)),
    }


def run(problems: Path, base_paths: list[Path], arm_paths: list[Path], chosen: Path, states: Path) -> dict:
    keys = json.loads(chosen.read_text())
    base = {row["key"]: row["correct"] for row in read_records(base_paths)}
    arm = {row["key"]: row["correct"] for row in read_records(arm_paths)}
    missing = [f"{key}#{kind}" for key in keys for kind in KINDS if f"{key}#{kind}" not in arm]
    if missing:
        raise ValueError(f"{len(missing)} perturbed arms are missing, e.g. {missing[0]}")
    texts = {row["key"]: row["text"] for row in map(json.loads, problems.read_text().splitlines())}
    readers: dict = {}
    for name in (*ANCESTORS, *CHALLENGE):
        saved = np.load(states / f"{name}.npz")
        index = {key: i for i, key in enumerate(saved["keys"].tolist())}
        rows = [index[key] for key in keys]
        readers[name] = np.hstack([saved["middle"][rows], saved["final"][rows]])
    readers["text"] = text_features([{"text": texts[key]} for key in keys])
    return evaluate(
        np.asarray([base[key] for key in keys], float),
        np.asarray([[arm[f"{key}#{kind}"] for kind in KINDS] for key in keys], float),
        readers,
    )


def selection_null(base_paths: list[Path], arm_paths: list[Path], chosen: Path) -> dict:
    """The selection-aware null for the chosen problems, with the prior fitted on every base-arm count."""
    records = read_records(base_paths)
    prior = beta_prior(np.asarray([row["correct"] for row in records], float))
    base = {row["key"]: row["correct"] for row in records}
    arm = {row["key"]: row["correct"] for row in read_records(arm_paths)}
    keys = json.loads(chosen.read_text())
    counts = np.asarray([base[key] for key in keys], float)
    drop = max_drop(counts, np.asarray([[arm[f"{key}#{kind}"] for kind in KINDS] for key in keys], float))
    return {
        "prior": prior,
        "base_problems": len(records),
        "selection_aware": selection_aware_null(counts, drop, prior, np.random.default_rng(SEED)),
        "observed_base": noise_null(counts, drop, np.random.default_rng(SEED)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pick = commands.add_parser("select", help="write the M chosen problem keys")
    pick.add_argument("--base", type=Path, nargs="+", required=True, help="base-arm records, in block order")
    pick.add_argument("--variants", type=Path, required=True)
    pick.add_argument("--seconds-left", type=float, required=True)
    pick.add_argument("--seconds-per-problem", type=float, nargs="+", required=True, help="one per host")
    pick.add_argument("--out", type=Path, required=True)
    null = commands.add_parser("selection-null", help="the selection-aware noise null for the chosen problems")
    null.add_argument("--base", type=Path, nargs="+", required=True)
    null.add_argument("--arms", type=Path, nargs="+", required=True)
    null.add_argument("--chosen", type=Path, required=True)
    score = commands.add_parser("run")
    score.add_argument("--problems", type=Path, required=True)
    score.add_argument("--base", type=Path, nargs="+", required=True)
    score.add_argument("--arms", type=Path, nargs="+", required=True)
    score.add_argument("--chosen", type=Path, required=True)
    score.add_argument("--states", type=Path, required=True, help="directory with the six readers' <name>.npz")
    args = parser.parse_args()
    if args.command == "select":
        variants = [json.loads(line) for line in args.variants.read_text().splitlines()]
        keys = select(read_records(args.base), variants, args.seconds_left, args.seconds_per_problem)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(keys) + "\n")
        print(len(keys), "problems chosen")
    elif args.command == "selection-null":
        print(json.dumps(selection_null(args.base, args.arms, args.chosen), indent=1))
    else:
        print(json.dumps(run(args.problems, args.base, args.arms, args.chosen, args.states), indent=1))


if __name__ == "__main__":
    main()
