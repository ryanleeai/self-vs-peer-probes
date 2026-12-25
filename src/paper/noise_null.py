"""Is the "family-specific" residual target leftover shared difficulty?

Solve counts are redrawn from a one-factor
binomial model in which every family depends on a problem only through its shared difficulty, with each problem's
own sample counts, and the residual targets of `paper.self_knowledge` are rebuilt and probed exactly as on the real
counts by the same readers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import binom, spearmanr

from paper.self_knowledge import ANCESTORS, CHALLENGE, R1_SAMPLES, SEED, design, load_states, logit_rate, out_of_fold

READERS = (*ANCESTORS, *CHALLENGE)
COMPONENTS = 1024
REPLICATES = (0, 1, 2)
NULL_CEILING = 0.10
MARGIN = 0.15
SHARE = 0.6
TOLERANCE = 0.01


def components(states: np.ndarray, count: int = COMPONENTS) -> np.ndarray:
    """Standardized states projected on their top ``count`` principal components (randomized PCA, seed 0)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(states)
    return PCA(count, svd_solver="randomized", random_state=SEED).fit_transform(scaled)


def log(message: str, started: float) -> None:
    print(f"[{time.monotonic() - started:7.0f}s] {message}", flush=True)


def counts(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Successes and trials per problem for the five columns: Olmo DPO, Olmo SFT, R1-Distill 1.5B, 7B, 32B."""
    successes = np.asarray([[row["dpo"][0], row["sft"][0], *row["r1"]] for row in rows], float)
    trials = np.asarray([[row["dpo"][1], row["sft"][1], *[R1_SAMPLES] * 3] for row in rows], float)
    return successes, trials


def shared_difficulty(successes: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """The mean of the five standardized logit solve rates."""
    rates = logit_rate(successes, trials)
    return ((rates - rates.mean(0)) / rates.std(0)).mean(1)


def fit_link(successes: np.ndarray, trials: np.ndarray, factor: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood ``(a, b)`` of a binomial logistic regression of one column's counts on ``factor``,
    fitted as weighted success and failure rows."""
    from sklearn.linear_model import LogisticRegression

    x = np.concatenate([factor, factor])[:, None]
    y = np.concatenate([np.ones(len(factor)), np.zeros(len(factor))])
    weights = np.concatenate([successes, trials - successes])
    model = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(x, y, sample_weight=weights)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def calibrated_slope(a: float, b: float, factor: np.ndarray, trials: np.ndarray, target: float) -> float:
    """The slope ``f * b`` whose binomial draws (fixed seed-0 quantiles, so the variance is monotone in ``f``) give a
    logit-rate variance within ``TOLERANCE`` of ``target``, found by bisection on ``f``."""
    quantiles = np.random.default_rng(0).uniform(size=len(factor))

    def variance(scale: float) -> float:
        drawn = binom.ppf(quantiles, trials, expit(a + scale * b * factor))
        return float(logit_rate(drawn, trials).var())

    low, high = 0.0, 1.0
    while variance(high) < target:
        high *= 2
        if high > 64:
            raise RuntimeError("no slope reaches the real variance")
    for _ in range(60):
        middle = (low + high) / 2
        value = variance(middle)
        if abs(value - target) <= TOLERANCE * target:
            return middle * b
        low, high = (middle, high) if value < target else (low, middle)
    raise RuntimeError("bisection did not reach the tolerance")


def simulate(rows: list[dict], seed: int, calibrated: bool = False) -> tuple[list[dict], dict]:
    """Rows with every count redrawn from the one-factor model, and the real and simulated logit-rate variances.
    With ``calibrated``, each column's slope is rescaled so its simulated logit-rate variance matches the real one."""
    successes, trials = counts(rows)
    factor = shared_difficulty(successes, trials)
    real_variance = logit_rate(successes, trials).var(0)
    rng = np.random.default_rng(seed)
    drawn = np.empty_like(successes)
    for column in range(successes.shape[1]):
        a, b = fit_link(successes[:, column], trials[:, column], factor)
        if calibrated:
            b = calibrated_slope(a, b, factor, trials[:, column], float(real_variance[column]))
        drawn[:, column] = rng.binomial(trials[:, column].astype(int), expit(a + b * factor))
    simulated = [
        {**row, "dpo": [int(k[0]), row["dpo"][1]], "sft": [int(k[1]), row["sft"][1]], "r1": [int(x) for x in k[2:]]}
        for row, k in zip(rows, drawn, strict=True)
    ]
    variances = {
        "real": real_variance.tolist(),
        "simulated": logit_rate(drawn, trials).var(0).tolist(),
    }
    return simulated, variances


def verdict(real: dict[str, float], null: dict[str, float]) -> str:
    """The criteria from each residual's median real and median null Spearman."""
    if any(null[r] >= SHARE * real[r] for r in real):
        return "leftover difficulty explains most of it"
    if all(null[r] <= NULL_CEILING and real[r] - null[r] >= MARGIN for r in real):
        return "family-specific signal survives"
    return "partly"


def spearmans(rows: list[dict], readers: dict[str, np.ndarray]) -> tuple[dict[str, dict[str, float]], dict]:
    """Each residual's per-reader Spearman, and the residuals themselves."""
    results, truths = {}, {}
    for residual, (target, controls) in design(rows).items():
        truth, predicted = out_of_fold(target, controls, readers)
        results[residual] = {name: float(spearmanr(p, truth).statistic) for name, p in predicted.items()}
        truths[residual] = truth
    return results, truths


def run(pool_path: Path, states_dir: Path, calibrated: bool) -> dict:
    started = time.monotonic()
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    states = load_states(rows, {reader: states_dir / f"{reader}.npz" for reader in READERS})
    readers = {reader: components(states.pop(reader)) for reader in READERS}
    log("principal components done", started)
    real, truths = spearmans(rows, readers)
    log("real targets probed", started)
    factor = shared_difficulty(*counts(rows))
    replicates: list[dict[str, Any]] = []
    for seed in REPLICATES:
        simulated, variances = simulate(rows, seed, calibrated)
        null, _ = spearmans(simulated, readers)
        replicates.append({"seed": seed, "spearman": null, "logit_variance": variances})
        log(f"null replicate {seed} probed", started)
    real_median = {r: float(np.median(list(v.values()))) for r, v in real.items()}
    null_median = {
        r: float(np.mean([np.median(list(rep["spearman"][r].values())) for rep in replicates])) for r in real
    }
    return {
        "problems": len(rows),
        "calibrated": calibrated,
        "real": real,
        "replicates": replicates,
        "real_median": real_median,
        "null_median": null_median,
        "residual_correlation": float(spearmanr(truths["olmo"], truths["r1"]).statistic),
        "residual_vs_shared_difficulty": {r: float(spearmanr(t, factor).statistic) for r, t in truths.items()},
        "verdict": verdict(real_median, null_median),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("states", type=Path, help="directory holding <reader>.npz for all six readers")
    parser.add_argument("out", type=Path)
    parser.add_argument("--calibrated", action="store_true", help="rescale slopes to the real logit-rate variances")
    args = parser.parse_args()
    results = run(args.pool, args.states, args.calibrated)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(results["verdict"], results["real_median"], results["null_median"])


if __name__ == "__main__":
    main()
