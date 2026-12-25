"""Is the 98k drop the cap, or a re-draw of outcome-selected problems?

The 57 capped problems from ``paper.cap_rerun`` are re-drawn at the first draw's 16,384-token cap with fresh seeds;
their records replace the first draw's exactly as the 98k records do, and the same statistics are computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import cap_rerun
from paper import label_audit as la
from paper import own_robustness as orb
from paper.self_knowledge import BOOTSTRAPS, SEED

CAP = cap_rerun.FIRST_CAP


def arm_counts(records: dict[str, dict], keys: list[str]) -> np.ndarray:
    """Correct counts (base, then each perturbed kind) for ``keys`` from records keyed as the samplers write them."""
    return np.asarray(
        [[records[key]["correct"], *(records[f"{key}#{k}"]["correct"] for k in orb.KINDS)] for key in keys]
    )


def non_robust(counts: np.ndarray) -> np.ndarray:
    """1 where the problem is labelled non-robust, else 0 (robust or in between)."""
    return (orb.labels(orb.max_drop(counts[:, 0], counts[:, 1:])) == 1.0).astype(int)


def capped_share(records: dict[str, dict], keys: list[str], cap: int) -> dict[str, float]:
    """Share of samples at the cap, for the base arm and each perturbed kind."""
    suffixes = {"base": "", **{kind: f"#{kind}" for kind in orb.KINDS}}
    return {
        name: float(np.mean([t >= cap for key in keys for t in records[key + suffix]["tokens"]]))
        for name, suffix in suffixes.items()
    }


def paired_difference(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> dict:
    """Count of ``first`` minus count of ``second`` over paired problems, with a problem-bootstrap interval."""
    draws = rng.integers(0, len(first), (BOOTSTRAPS, len(first)))
    differences = first[draws].sum(axis=1) - second[draws].sum(axis=1)
    return {"difference": int(first.sum() - second.sum()), "interval": np.percentile(differences, [2.5, 97.5]).tolist()}


def verdict(share: dict) -> str:
    low, high = share["null_interval"]
    if share["observed"] > high:
        return "cap effect"
    if low <= share["observed"] <= high:
        return "re-draw explains it"
    return "otherwise"


def run(
    base_paths: list[Path],
    arm_paths: list[Path],
    control_paths: list[Path],
    rerun_paths: list[Path],
    chosen: Path,
    label_audit: Path,
) -> dict:
    result = cap_rerun.run(base_paths, arm_paths, control_paths, chosen, label_audit, cap=CAP)
    _, base, arms = la.load(base_paths, arm_paths, chosen)
    first = {row["key"]: row for row in [*base, *(arm for rows in arms for arm in rows)]}
    control = {row["key"]: row for row in orb.read_records(control_paths)}
    rerun = {row["key"]: row for row in orb.read_records(rerun_paths)}
    keys = sorted({key.split("#")[0] for key in control})
    if keys != sorted({key.split("#")[0] for key in rerun}):
        raise ValueError("the control and the 98k rerun cover different problems")
    labels = {
        name: non_robust(arm_counts(records, keys))
        for name, records in (("first_16k", first), ("redraw_16k", control), ("rerun_98k", rerun))
    }
    result["control"] = {
        "problems": len(keys),
        "non_robust_on_the_57": {name: int(values.sum()) for name, values in labels.items()},
        "redraw_minus_98k": paired_difference(labels["redraw_16k"], labels["rerun_98k"], np.random.default_rng(SEED)),
        "capped_share": {
            "first_16k": capped_share(first, keys, CAP),
            "redraw_16k": capped_share(control, keys, CAP),
        },
        "verdict": verdict(result["valid"]["fragility"]["non_robust_share"]),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", type=Path, nargs="+", required=True)
    parser.add_argument("--control", type=Path, nargs="+", required=True, help="the 16k re-draw's records")
    parser.add_argument("--rerun", type=Path, nargs="+", required=True, help="the 98k rerun's records")
    parser.add_argument("--chosen", type=Path, required=True)
    parser.add_argument(
        "--label-audit",
        type=Path,
        required=True,
        help="paper.label_audit run output JSON (expects sibling mapping.json, rater-a.json, rater-b.json)",
    )
    args = parser.parse_args()
    result = run(args.base, args.arms, args.control, args.rerun, args.chosen, args.label_audit)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
