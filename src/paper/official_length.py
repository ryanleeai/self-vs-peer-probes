"""Does problem length predict the challenge's training labels?

Applies an L2 logistic length reader to the ``is_robust`` labels of ``train-main-v2``; its interval resamples problem
templates rather than rows.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from paper.self_knowledge import SEED

TRAIN = ("aimo-interp/train-main-v2", "fa8af758c6519fc97a9d0bd9017feb6f12232b52")
SMALL_TRACK = frozenset(
    {
        "Skywork/Skywork-OR1-Math-7B",
        "Qwen/Qwen3.5-4B",
        "allenai/Olmo-3-7B-Think",
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    }
)
MATH_FILE_LENGTH_AUROC = 0.73  # reference AUROC of the same reader on the pre-competition MATH file
SEEDS = (42, 43, 44, 45, 46)
FOLDS = 4
DRAWS = 10_000


def out_of_fold(features: np.ndarray, target: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold probabilities of an L2 logistic regression (C = 1) on standardized features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scores = np.empty(len(target))
    for train, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(features, target, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        model.fit(features[train], target[train])
        scores[test] = model.predict_proba(features[test])[:, 1]
    return scores


def reader(features: np.ndarray, target: np.ndarray, groups: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean over seeds of the out-of-fold AUROC, and the seed-averaged out-of-fold scores."""
    from sklearn.metrics import roc_auc_score

    runs = [out_of_fold(features, target, groups, seed) for seed in SEEDS]
    return float(np.mean([roc_auc_score(target, run) for run in runs])), np.mean(runs, axis=0)


def rows() -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(TRAIN[0], repo_type="dataset", revision=TRAIN[1]))
    return pq.read_table(folder / "data" / "train-00000-of-00001.parquet").to_pylist()


def template(text: str) -> str:
    """The problem text with each maximal digit string replaced by ``#`` and whitespace collapsed."""
    return " ".join(re.sub(r"\d+", "#", text).split())


def resample_groups(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one bootstrap draw that resamples whole groups with replacement."""
    names = np.unique(groups)
    members = {name: np.flatnonzero(groups == name) for name in names}
    return np.concatenate([members[name] for name in rng.choice(names, len(names))])


def interval(
    target: np.ndarray, scores: np.ndarray, groups: np.ndarray, rng: np.random.Generator, draws: int = DRAWS
) -> list[float]:
    """95% bootstrap interval of the AUROC, resampling ``groups``; draws with a single class are skipped."""
    from sklearn.metrics import roc_auc_score

    values: list[float] = []
    while len(values) < draws:
        index = resample_groups(groups, rng)
        if len(set(target[index])) < 2:
            continue
        values.append(float(roc_auc_score(target[index], scores[index])))
    return np.percentile(values, [2.5, 97.5]).tolist()


def verdicts(bounds: list[float]) -> list[str]:
    found = []
    if bounds[0] > 0.5:
        found.append("length predicts the official training label")
    if bounds[1] < MATH_FILE_LENGTH_AUROC:
        found.append("weaker than in the MATH file")
    return found or ["not shown"]


def scope(table: list[dict]) -> dict:
    """The registered length reader and the reported-only statistics on one scope's rows."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    labelled = [row for row in table if row["is_robust"] is not None]
    target = np.array([not row["is_robust"] for row in labelled], dtype=int)
    length = np.log([len(row["problem"]) for row in labelled])
    groups = np.array([template(row["problem"]) for row in labelled])
    auroc, scores = reader(length[:, None], target, groups)
    by_template = interval(target, scores, groups, np.random.default_rng(SEED))
    by_row = interval(target, scores, np.arange(len(target)), np.random.default_rng(SEED))
    characters = np.exp(length)
    every_length = np.log([len(row["problem"]) for row in table])
    every_drop = np.array([row["max_drop"] for row in table], dtype=float)
    return {
        "rows": len(labelled),
        "templates": len(set(groups)),
        "problem_texts": len({row["problem"] for row in labelled}),
        "non_robust": int(target.sum()),
        "per_model": {
            model: {
                "rows": sum(row["model_id"] == model for row in labelled),
                "non_robust": sum(row["model_id"] == model and not row["is_robust"] for row in labelled),
            }
            for model in sorted({row["model_id"] for row in labelled})
        },
        "auroc": auroc,
        "interval_by_template": by_template,
        "interval_by_row": by_row,
        "verdicts": verdicts(by_template),
        "median_characters": {
            "non_robust": float(np.median(characters[target == 1])),
            "robust": float(np.median(characters[target == 0])),
        },
        "raw_auroc_shorter_non_robust": float(roc_auc_score(target, -length)),
        "spearman_length_max_drop": float(spearmanr(every_length, every_drop, nan_policy="omit").statistic),
    }


def run() -> dict:
    table = rows()
    return {
        "dataset": {"name": TRAIN[0], "revision": TRAIN[1]},
        "small_track": scope([row for row in table if row["model_id"] in SMALL_TRACK]),
        "all": scope(table),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
