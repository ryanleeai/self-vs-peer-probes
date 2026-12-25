"""Does Skywork's own robustness label survive a higher token cap?

The 57 own-robustness problems with a sample at the 16,384 cap were resampled (all four arms, same seeds) at 98,304
tokens; their records replace the first draw's, and the statistics of ``paper.label_audit`` are recomputed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import label_audit as la
from paper import own_robustness as orb
from paper.self_knowledge import SEED

FIRST_CAP = 16_384
RERUN_CAP = 98_304
CONTINUATION = 0.9


def reproducibility(first: dict[str, dict], rerun: dict[str, dict]) -> dict:
    """Share of rerun samples whose first-draw trace finished under ``FIRST_CAP`` with the token count of the rerun."""
    same = total = 0
    for key, row in rerun.items():
        for before, after in zip(first[key]["tokens"], row["tokens"], strict=True):
            if before < FIRST_CAP:
                total += 1
                same += before == after
    share = same / total
    return {
        "compared": total,
        "same": same,
        "share": share,
        "mode": "continuation" if share >= CONTINUATION else "fresh draw",
    }


def selection_null(
    base: np.ndarray, drop: np.ndarray, rerun: np.ndarray, prior: tuple[float, float], rng: np.random.Generator
) -> dict:
    """``own_robustness.selection_aware_null`` where rerun problems also redraw their base arm from the true rate."""
    a, b = prior
    rates = rng.beta(a + base, b + orb.SAMPLES - base, (orb.NOISE_DRAWS, len(base)))
    arms = rng.binomial(orb.SAMPLES, np.repeat(rates[:, :, None], orb.ARMS, axis=2))
    drawn_base = rng.binomial(orb.SAMPLES, rates)
    null_base = np.where(rerun[None, :], drawn_base, base[None, :])
    return orb._compare(drop, (null_base - arms.min(axis=2)) / orb.SAMPLES)


def combine(keys: list[str], first: dict[str, dict], rerun: dict[str, dict]) -> tuple[list[dict], list[list[dict]]]:
    """Base and arm records per problem, the rerun's where it exists."""
    pick = {**first, **rerun}
    return [pick[key] for key in keys], [[pick[f"{key}#{kind}"] for kind in orb.KINDS] for key in keys]


def analyse(
    full: np.ndarray, tokens: np.ndarray, selection: np.ndarray, rerun: np.ndarray, prior: tuple[float, float]
) -> dict:
    drop = orb.max_drop(full[:, 0], full[:, 1:])
    part = la.audit(full, tokens, np.random.default_rng(SEED))
    stats = part["statistics"]
    null = la.noise_null(full[:, 0], prior, np.random.default_rng(SEED))
    part["base_reader_null"] = la.null_verdict(stats["base_reader"]["value"], null["base_reader"])
    part["cross_arm_null"] = la.null_verdict(stats["cross_arm"]["value"], null["cross_arm"])
    part["fragility"] = selection_null(selection.astype(float), drop, rerun, prior, np.random.default_rng(SEED))
    share = part["fragility"]["non_robust_share"]
    part["fragility_verdict"] = (
        "fragility survives the cap"
        if share["observed"] > share["null_interval"][1]
        else "fragility was a cap artefact"
    )
    observed = {name: stats[name]["value"] for name in ("auroc", "partial_spearman")}
    length = la.length_null(full[:, 0].astype(float), tokens, np.random.default_rng(SEED))
    part["length_null"] = {
        "observed": observed,
        "null_interval": {name: np.percentile(values, [2.5, 97.5]).tolist() for name, values in length.items()},
        "verdict": la.length_null_verdict(observed, length),
    }
    part["length_verdict"] = (
        "length survives the cap"
        if stats["auroc"]["interval"][0] > 0.561 and stats["partial_spearman"]["interval"][0] > la.PARTIAL_LOWER
        else "length was a cap artefact"
    )
    return part


def valid(keys: list[str], label_audit: Path) -> np.ndarray:
    """The valid subset: problems none of whose model-written variants the combined raters judged invalid."""
    mapping = json.loads((label_audit.parent / "mapping.json").read_text())
    ratings = [json.loads((label_audit.parent / f"rater-{name}.json").read_text()) for name in ("a", "b")]
    verdict, _ = la.combine(*({mapping[i]: r for i, r in rating.items()} for rating in ratings))
    return np.asarray(la.subset(keys, verdict, strict=False))


def run(
    base_paths: list[Path],
    arm_paths: list[Path],
    rerun_paths: list[Path],
    chosen: Path,
    label_audit: Path,
    cap: int = RERUN_CAP,
) -> dict:
    """The statistics with the rerun's records replacing the first draw's; ``cap`` is the rerun's token cap."""
    keys, base, arms = la.load(base_paths, arm_paths, chosen)
    first = {row["key"]: row for row in [*base, *(arm for rows in arms for arm in rows)]}
    rerun_records = {row["key"]: row for row in orb.read_records(rerun_paths)}
    rerun_keys = {key.split("#")[0] for key in rerun_records}
    if any(f"{key}#{kind}" not in rerun_records for key in rerun_keys for kind in orb.KINDS):
        raise ValueError("a rerun problem is missing an arm")
    base_combined, arms_combined = combine(keys, first, rerun_records)
    full = la.counts(base_combined, arms_combined)
    tokens = np.asarray([np.mean(row["tokens"]) for row in base_combined])
    selection = np.asarray([row["correct"] for row in base], int)
    rerun = np.asarray([key in rerun_keys for key in keys])
    prior = orb.beta_prior(np.asarray([row["correct"] for row in orb.read_records(base_paths)], float))
    audit = json.loads(label_audit.read_text())
    keep = valid(keys, label_audit)
    drop_first = orb.max_drop(selection.astype(float), la.counts(base, arms)[:, 1:])
    drop_combined = orb.max_drop(full[:, 0], full[:, 1:])
    still_capped = sum(sum(t >= cap for t in row["tokens"]) for row in rerun_records.values())
    return {
        "rerun_problems": int(rerun.sum()),
        "reproducibility": reproducibility(first, rerun_records),
        "still_capped": still_capped,
        "mean_tokens_rerun": float(np.mean([t for row in rerun_records.values() for t in row["tokens"]])),
        "truncation": la.truncation(base_combined, arms_combined),
        "label_changes": {
            "max_drop_mean_change_rerun": float((drop_combined - drop_first)[rerun].mean()),
            "labels_changed": int(
                np.sum(
                    np.nan_to_num(orb.labels(drop_combined), nan=0.5) != np.nan_to_num(orb.labels(drop_first), nan=0.5)
                )
            ),
        },
        "first_draw_valid_non_robust_share": audit["valid"]["fragility"]["non_robust_share"]["observed"],
        "all": analyse(full, tokens, selection, rerun, prior),
        "valid": analyse(full[keep], tokens[keep], selection[keep], rerun[keep], prior),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", type=Path, nargs="+", required=True)
    parser.add_argument("--rerun", type=Path, nargs="+", required=True, help="rerun records from every host")
    parser.add_argument("--chosen", type=Path, required=True)
    parser.add_argument(
        "--label-audit",
        type=Path,
        required=True,
        help="paper.label_audit run output JSON (expects sibling mapping.json, rater-a.json, rater-b.json)",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.arms, args.rerun, args.chosen, args.label_audit), indent=1))


if __name__ == "__main__":
    main()
