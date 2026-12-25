"""A complete second draw of the 150 own-robustness problems at 98,304 tokens.

The 57 problems re-drawn in ``paper.cap_rerun`` and the 93 drawn here together replace every problem's
first-draw records. ``cap_rerun.run`` computes the statistics; this module applies the registered verdict and adds the
reported comparisons between the two draws. ``cap_rerun``'s verdict strings name the cap, which this check does not
vary, so they are removed from the result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import cap_rerun
from paper import label_audit as la
from paper import own_robustness as orb

PROBLEMS = 150
LABELS = ("robust", "in between", "non-robust")


def verdict(share: dict) -> str:
    """The registered criterion on the valid subset's non-robust share against its null interval."""
    low, high = share["null_interval"]
    if share["observed"] > high:
        return "fragility beyond noise"
    if share["observed"] >= low:
        return "within noise"
    return "below the null"


def label_names(drop: np.ndarray) -> list[str]:
    return [LABELS[1] if np.isnan(value) else LABELS[int(value) * 2] for value in orb.labels(drop)]


def crosstab(first: list[str], second: list[str]) -> dict[str, dict[str, int]]:
    """Counts of problems by first-draw label (rows) and second-draw label (columns)."""
    table = {row: dict.fromkeys(LABELS, 0) for row in LABELS}
    for a, b in zip(first, second, strict=True):
        table[a][b] += 1
    return table


def non_robust_share(names: list[str]) -> float:
    return sum(name == LABELS[2] for name in names) / len(names)


def run(
    base_paths: list[Path],
    arm_paths: list[Path],
    cap_rerun_paths: list[Path],
    drawn_paths: list[Path],
    chosen: Path,
    label_audit: Path,
) -> dict:
    """``cap_rerun_paths``: the cap-rerun records of the 57 problems; ``drawn_paths``: this module's records of the
    other 93."""
    result = cap_rerun.run(base_paths, arm_paths, [*cap_rerun_paths, *drawn_paths], chosen, label_audit)
    if result["rerun_problems"] != PROBLEMS:
        raise ValueError(f"the second draw covers {result['rerun_problems']} problems, not {PROBLEMS}")
    for part in ("all", "valid"):
        del result[part]["fragility_verdict"], result[part]["length_verdict"]
    result["verdict"] = verdict(result["valid"]["fragility"]["non_robust_share"])

    keys, base, arms = la.load(base_paths, arm_paths, chosen)
    first_records = {row["key"]: row for row in [*base, *(arm for rows in arms for arm in rows)]}
    second = {row["key"]: row for row in orb.read_records([*cap_rerun_paths, *drawn_paths])}
    first_counts = la.counts(base, arms)
    second_counts = la.counts(*cap_rerun.combine(keys, first_records, second))
    first = label_names(orb.max_drop(first_counts[:, 0], first_counts[:, 1:]))
    later = label_names(orb.max_drop(second_counts[:, 0], second_counts[:, 1:]))
    keep = cap_rerun.valid(keys, label_audit)
    drawn_keys = {row["key"].split("#")[0] for row in orb.read_records(drawn_paths)}
    drawn_here = [key in drawn_keys for key in keys]
    result["labels"] = {
        "all": crosstab(first, later),
        "valid": crosstab(*([name for name, k in zip(names, keep, strict=True) if k] for names in (first, later))),
    }
    result["drawn_here"] = {
        "problems": sum(drawn_here),
        "first_draw_non_robust_share": non_robust_share([n for n, d in zip(first, drawn_here, strict=True) if d]),
        "second_draw_non_robust_share": non_robust_share([n for n, d in zip(later, drawn_here, strict=True) if d]),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", type=Path, nargs="+", required=True)
    parser.add_argument("--cap-rerun", type=Path, nargs="+", required=True, help="cap-rerun records of the 57 problems")
    parser.add_argument("--drawn", type=Path, nargs="+", required=True, help="this check's records, from every host")
    parser.add_argument("--chosen", type=Path, required=True)
    parser.add_argument(
        "--label-audit",
        type=Path,
        required=True,
        help="paper.label_audit run output JSON (expects sibling mapping.json, rater-a.json, rater-b.json)",
    )
    args = parser.parse_args()
    result = run(args.base, args.arms, args.cap_rerun, args.drawn, args.chosen, args.label_audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    share = result["valid"]["fragility"]["non_robust_share"]
    print(json.dumps({"verdict": result["verdict"], "valid_non_robust_share": share}))


if __name__ == "__main__":
    main()
