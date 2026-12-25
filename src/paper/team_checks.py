"""The report's diagnostics that a team can run on its own robustness probe and labels.

``python -m paper.team_checks data.npz`` prints a JSON report. The archive holds, for n labelled rows:

- ``label`` (n,): 1 for non-robust, 0 for robust;
- ``groups`` (n,): problem identifiers, so folds and bootstraps keep a problem's rows together;
- ``states`` (n, d): the judged model's prompt states; ``other`` (n, e): another model's states on the same rows;
- ``length`` (n,): each original problem's length;
- ``difficulty`` (n,), optional: each row's problem difficulty, such as the judged model's accuracy on the original
  problem. With it, difficulty joins length as a baseline.

With the optional label-building block (all keys or none), for m problems with k perturbed arms:

- ``samples`` (): samples per arm; ``base`` (m,) and ``arms`` (m, k): correct counts;
- ``prior_base`` (p,): base counts of every candidate problem before any selection on them;
- ``base_finished`` (m,) and ``arms_finished`` (m, k): samples that finished under the generation cap.

Labels follow the challenge's thresholds on the largest drop from base to any arm: robust at most ``ROBUST``,
non-robust at least ``NON_ROBUST``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROBUST = 0.10
NON_ROBUST = 0.25
FOLDS = 5
SEED = 0
BOOTSTRAPS = 2000
NULL_DRAWS = 1000
BUILD_KEYS = ("samples", "base", "arms", "prior_base", "base_finished", "arms_finished")


def out_of_fold(features: np.ndarray, label: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities of an L2 logistic probe on standardized features, folds grouped by problem."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scores = np.empty(len(label))
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(features, label, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(features[train], label[train])
        scores[test] = model.predict_proba(features[test])[:, 1]
    return scores


def _auroc(label: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(label, scores))


def paired_difference(label: np.ndarray, first: np.ndarray, second: np.ndarray, groups: np.ndarray) -> dict:
    """AUROC of ``first`` minus that of ``second``, with a 95% bootstrap interval over problems."""
    rng = np.random.default_rng(SEED)
    problems = np.unique(groups)
    rows = {problem: np.flatnonzero(groups == problem) for problem in problems}
    draws = []
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rows[problem] for problem in rng.choice(problems, len(problems))])
        if label[index].min() == label[index].max():
            continue
        draws.append(_auroc(label[index], first[index]) - _auroc(label[index], second[index]))
    return {
        "difference": _auroc(label, first) - _auroc(label, second),
        "interval": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def probe_checks(data: dict) -> dict:
    """The judged model's probe against another model's state, and its gain beyond problem length and, when given,
    difficulty. Each gain compares a probe on the baseline plus the own probe's out-of-fold score with the baseline
    alone."""
    label, groups = data["label"].astype(int), data["groups"]
    own = out_of_fold(data["states"], label, groups)
    other = out_of_fold(data["other"], label, groups)
    log_length = np.log(data["length"].astype(float))[:, None]
    length = out_of_fold(log_length, label, groups)
    joint = out_of_fold(np.column_stack([log_length, own]), label, groups)
    report = {
        "auroc": {"own": _auroc(label, own), "other": _auroc(label, other), "length": _auroc(label, length)},
        "own_minus_other": paired_difference(label, own, other, groups),
        "probe_beyond_length": paired_difference(label, joint, length, groups),
    }
    if "difficulty" in data:
        baselines = np.column_stack([log_length, data["difficulty"].astype(float)])
        difficulty = out_of_fold(baselines[:, 1:], label, groups)
        both = out_of_fold(baselines, label, groups)
        both_and_own = out_of_fold(np.column_stack([baselines, own]), label, groups)
        report["auroc"]["difficulty"] = _auroc(label, difficulty)
        report["auroc"]["length_and_difficulty"] = _auroc(label, both)
        report["probe_beyond_length_and_difficulty"] = paired_difference(label, both_and_own, both, groups)
    return report


def max_drop(base: np.ndarray, arms: np.ndarray, samples: int) -> np.ndarray:
    """Base accuracy minus the lowest perturbed accuracy, per problem (broadcasts over leading draw axes)."""
    return (base - arms.min(axis=-1)) / samples


def beta_prior(counts: np.ndarray, samples: int) -> tuple[float, float]:
    """Maximum-likelihood beta-binomial prior (a, b) for correct counts out of ``samples``."""
    from scipy.optimize import minimize
    from scipy.special import betaln

    def loss(log_ab: np.ndarray) -> float:
        a, b = np.exp(log_ab)
        return -float(np.sum(betaln(a + counts, b + samples - counts) - betaln(a, b)))

    fit = minimize(loss, np.zeros(2), method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError(f"beta-binomial fit failed: {fit.message}")
    a, b = np.exp(fit.x)
    return float(a), float(b)


def noise_null(base: np.ndarray, arms: np.ndarray, samples: int, prior: tuple[float, float]) -> dict:
    """Observed non-robust share against a null with no perturbation effect: each problem's true rate drawn from its
    posterior given its base count (so selecting problems on that count does not shrink the null), every arm redrawn
    from it."""
    rng = np.random.default_rng(SEED)
    a, b = prior
    rates = rng.beta(a + base, b + samples - base, (NULL_DRAWS, len(base)))
    draws = rng.binomial(samples, np.repeat(rates[:, :, None], arms.shape[1], axis=2))
    null = (max_drop(base[None, :], draws, samples) >= NON_ROBUST - 1e-12).mean(axis=1)
    observed = float((max_drop(base, arms, samples) >= NON_ROBUST - 1e-12).mean())
    median, upper = float(np.median(null)), float(np.percentile(null, 97.5))
    return {
        "non_robust_share": observed,
        "null_median": median,
        "null_interval": np.percentile(null, [2.5, 97.5]).tolist(),
        "beyond_noise": observed > upper,
        "smallest_flagged_excess": upper - median,
    }


def cap_share(base: np.ndarray, arms: np.ndarray, base_finished: np.ndarray, arms_finished: np.ndarray) -> dict:
    """Share of correct answers lost from base to each arm that are matched by added capped traces."""
    lost = np.maximum(base[:, None] - arms, 0)
    added = np.maximum(base_finished[:, None] - arms_finished, 0)
    matched = np.minimum(lost, added)
    total_lost = int(lost.sum())
    total_matched = int(matched.sum())
    return {"lost": total_lost, "matched": total_matched, "share": total_matched / total_lost if total_lost else None}


def build_checks(data: dict) -> dict:
    samples = int(data["samples"])
    prior = beta_prior(data["prior_base"], samples)
    return {
        "prior": prior,
        "noise_null": noise_null(data["base"], data["arms"], samples, prior),
        "cap": cap_share(data["base"], data["arms"], data["base_finished"], data["arms_finished"]),
    }


def run(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    present = [key for key in BUILD_KEYS if key in data]
    if present and len(present) != len(BUILD_KEYS):
        missing = sorted(set(BUILD_KEYS) - set(present))
        raise KeyError(f"the label-building block needs all of {BUILD_KEYS}; missing {missing}")
    report = {"probe": probe_checks(data)}
    if present:
        report["label"] = build_checks(data)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    print(json.dumps(run(parser.parse_args().data), indent=2))


if __name__ == "__main__":
    main()
