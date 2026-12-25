"""The pre-competition MATH file's decay-causing variants beyond the agg summary rows.

``math-robust-final.csv`` in the organizers' baseline repository (the pre-competition MATH file) holds the agg
summary (OVERALL) rows and per-family rows; the per-family rows list decay-causing variants that the summary rows do
not. ``sheet`` writes those unrated variants for blind raters; ``run`` combines their ratings with those of the summary
rows' variants (``paper.official_audit``) and scores the file as a whole.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from paper.label_audit import combine
from paper.official_audit import UNSOLVABLE, wilson
from paper.self_knowledge import SEED

KIT_SHA256 = "8dd59857fedc708dc9bf3ce6cbc832db1cf85d64cf34855e90649a92a840d241"
OVERALL = "OVERALL"
NON_ROBUST_DECAY = 0.25
CLUSTER_DRAWS = 10_000


def read_kit(path: Path) -> list[dict]:
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != KIT_SHA256:
        raise ValueError(f"{path} is not the pinned MATH file (sha256 {digest})")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def decay_variants(table: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Each distinct (problem, family, text) among all rows' decay-causing variants, with its original and its
    released accuracies; the unsolvable-by-design family is left out."""
    out: dict[tuple[str, str, str], dict] = {}
    for row in table:
        for item in json.loads(row["permutations_causing_decay"] or "[]"):
            if item["permutation_type"] == UNSOLVABLE:
                continue
            key = (row["problem_id"], item["permutation_type"], item["question"])
            entry = out.setdefault(key, {"original": row["original_problem"], "accuracies": []})
            entry["accuracies"].append(float(item["variant_accuracy"]))
    return out


def sheet(found: dict[tuple[str, str, str], dict], rng: np.random.Generator) -> tuple[list[dict], dict]:
    """One shuffled rater sheet (id, family, original, variant) and the id → variant mapping kept from raters."""
    keys = sorted(found)
    shown, mapping = [], {}
    for number, index in enumerate(rng.permutation(len(keys))):
        problem, family, text = keys[index]
        ident = f"x{number:03d}"
        mapping[ident] = [problem, family, text]
        shown.append({"id": ident, "family": family, "original": found[keys[index]]["original"], "variant": text})
    return shown, mapping


def share_verdict(interval: list[float]) -> str:
    if interval[1] < 0.5:
        return "mostly valid"
    if interval[0] > 0.5:
        return "mostly invalid"
    return "mixed"


def label_verdict(share: float) -> str:
    if share >= 0.5:
        return "official non-robust labels are mostly invalid perturbations"
    if share >= 0.2:
        return "partly invalid perturbations"
    return "not shown"


def clustered_share(verdict: dict[tuple[str, str, str], str], rng: np.random.Generator) -> list[float]:
    """Problem-clustered bootstrap 95% interval of the invalid share."""
    problems = sorted({key[0] for key in verdict})
    per_problem = np.asarray(
        [
            [sum(v == "invalid" for k, v in verdict.items() if k[0] == p), sum(k[0] == p for k in verdict)]
            for p in problems
        ],
        float,
    )
    draws = rng.integers(0, len(problems), (CLUSTER_DRAWS, len(problems)))
    sums = per_problem[draws].sum(axis=1)
    return np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5]).tolist()


def support(table: list[dict], verdict: dict[tuple[str, str, str], str]) -> dict:
    """Per non-robust OVERALL row (a problem can have several), whether any decay-causing variant of its problem
    anywhere in the file is rated valid, and whether a valid one sits in a family whose per-family row decays by at
    least ``NON_ROBUST_DECAY``. Supported problems are listed once each."""
    overall = [row for row in table if row["permutation_type"] == OVERALL and row["model_is_robust"] == "False"]
    decay = {
        (row["problem_id"], row["permutation_type"]): float(row["absolute_accuracy_decay"])
        for row in table
        if row["permutation_type"] != OVERALL
    }
    supported_rows, supported, strong = 0, set(), set()
    for row in overall:
        problem = row["problem_id"]
        valid = [key for key, value in verdict.items() if key[0] == problem and value == "valid"]
        if valid:
            supported_rows += 1
            supported.add(problem)
        if any(decay.get((problem, key[1]), 0.0) >= NON_ROBUST_DECAY for key in valid):
            strong.add(problem)
    non_robust = len(overall)
    non_robust_problems = len({row["problem_id"] for row in overall})
    unsupported = non_robust - supported_rows
    unsupported_problems = non_robust_problems - len(supported)
    return {
        "non_robust": non_robust,
        "non_robust_problems": non_robust_problems,
        "supported_rows": supported_rows,
        "supported": sorted(supported),
        "unsupported": unsupported,
        "unsupported_problems": unsupported_problems,
        "unsupported_share": unsupported / non_robust,
        "verdict": label_verdict(unsupported / non_robust),
        "supported_with_family_decay": sorted(strong),
    }


def run(table: list[dict], summary: tuple[dict, list[dict]], per_family: tuple[dict, list[dict]]) -> dict:
    """``summary`` and ``per_family`` are each (id → variant mapping, [rater A, rater B]): the summary rows' rated
    variants and this sheet's."""
    found = decay_variants(table)
    verdict: dict[tuple[str, str, str], str] = {}
    kappas = {}
    for name, (mapping, raters) in (("summary", summary), ("per_family", per_family)):
        combined, kappas[name] = combine(*raters)
        verdict.update({tuple(mapping[ident]): value for ident, value in combined.items()})
    if set(verdict) != set(found):
        raise ValueError("the ratings do not cover the file's decay-causing variants exactly")
    family_keys = {tuple(value) for value in per_family[0].values()}

    def counts(keys) -> dict:
        values = [verdict[key] for key in keys]
        return {name: values.count(name) for name in ("valid", "doubtful", "invalid")}

    family_counts = counts(family_keys)
    family_interval = wilson(family_counts["invalid"], len(family_keys))
    file_counts = counts(found)
    accuracy = {
        name: float(np.mean([a for key in family_keys if verdict[key] == name for a in found[key]["accuracies"]]))
        if any(verdict[key] == name for key in family_keys)
        else None
        for name in ("valid", "doubtful", "invalid")
    }
    by_family: dict[str, dict] = {}
    for key in sorted(family_keys):
        family = by_family.setdefault(key[1], {"valid": 0, "doubtful": 0, "invalid": 0})
        family[verdict[key]] += 1
    return {
        "kappa_per_family": kappas["per_family"],
        "per_family": {
            "variants": len(family_keys),
            "counts": family_counts,
            "by_family": by_family,
            "invalid_share": family_counts["invalid"] / len(family_keys),
            "invalid_share_interval": family_interval,
            "verdict": share_verdict(family_interval),
            "mean_released_accuracy": accuracy,
        },
        "file": {
            "variants": len(found),
            "counts": file_counts,
            "invalid_share": file_counts["invalid"] / len(found),
            "wilson": wilson(file_counts["invalid"], len(found)),
            "problem_clustered": clustered_share(verdict, np.random.default_rng(SEED)),
        },
        "labels": support(table, verdict),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("sheet")
    write.add_argument("kit", type=Path, help="math-robust-final.csv from the organizers' baseline repository")
    write.add_argument("--rated", type=Path, required=True, help="the summary rows' id → variant mapping")
    write.add_argument("--out", type=Path, required=True)
    write.add_argument("--mapping", type=Path, required=True)
    score = commands.add_parser("run")
    score.add_argument("kit", type=Path)
    score.add_argument("--rated", type=Path, required=True)
    score.add_argument("--rated-ratings", type=Path, nargs=2, required=True)
    score.add_argument("--mapping", type=Path, required=True)
    score.add_argument("--ratings", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    table = read_kit(args.kit)
    rated = json.loads(args.rated.read_text())
    if args.command == "sheet":
        done = {tuple(value) for value in rated.values()}
        found = {key: value for key, value in decay_variants(table).items() if key not in done}
        shown, mapping = sheet(found, np.random.default_rng(SEED))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(shown, indent=1, ensure_ascii=False) + "\n")
        args.mapping.parent.mkdir(parents=True, exist_ok=True)
        args.mapping.write_text(json.dumps(mapping, indent=1) + "\n")
        print(len(shown), "variants")
        return
    load = lambda paths: [json.loads(path.read_text()) for path in paths]  # noqa: E731
    out = run(table, (rated, load(args.rated_ratings)), (json.loads(args.mapping.read_text()), load(args.ratings)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
