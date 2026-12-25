"""The label audit on the organizers' released data.

Rates the released decay-causing variants blind (the rater sheets and verdicts of ``paper.label_audit``) and runs
the validation-sample noise test with Holm correction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper.label_audit import combine
from paper.self_knowledge import SEED

SAMPLE_FULL = ("aimo-interp/aimo-interp-challenge-sample-full", "c0ffb7e678294cc8819d50d979ba28ba49bd02d0")
AGG = ("aimo-interp/augmented-sample-math-agg", "f972ced0705096f8d7ca7fac30825900b8b7fb6a")
VAL = ("aimo-interp/val-sample", "1ae454ec1fad9727084eda8f9f3c9ae2239b21de")
UNSOLVABLE = "expert_no_solution"
SHEETS = 3
FLOOR = 0.02


def rows(dataset: tuple[str, str]) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(dataset[0], repo_type="dataset", revision=dataset[1]))
    return pq.read_table(folder / "data" / "validation-00000-of-00001.parquet").to_pylist()


def variants(table: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Each distinct (problem, family, text) among the decay-causing variants, with its original and its decay
    entries (model, variant accuracy); the unsolvable-by-design family is left out."""
    out: dict[tuple[str, str, str], dict] = {}
    originals: dict[str, str] = {}
    for row in table:
        if originals.setdefault(row["problem_id"], row["original_problem"]) != row["original_problem"]:
            raise ValueError(f"problem {row['problem_id']} has two original texts")
        for item in json.loads(row["permutations_causing_decay"] or "[]"):
            if item["permutation_type"] == UNSOLVABLE:
                continue
            key = (row["problem_id"], item["permutation_type"], item["question"])
            entry = out.setdefault(key, {"original": row["original_problem"], "entries": []})
            entry["entries"].append((row["model_id"], float(item["variant_accuracy"])))
    return out


def sheets(found: dict[tuple[str, str, str], dict], rng: np.random.Generator) -> tuple[list[list[dict]], dict]:
    """Shuffled rater sheets (id, family, original, variant) and the id → variant mapping kept from raters."""
    keys = sorted(found)
    shown, mapping = [], {}
    for number, index in enumerate(rng.permutation(len(keys))):
        problem, family, text = keys[index]
        ident = f"w{number:03d}"
        mapping[ident] = [problem, family, text]
        shown.append({"id": ident, "family": family, "original": found[keys[index]]["original"], "variant": text})
    return [list(part) for part in np.array_split(np.asarray(shown, dtype=object), SHEETS)], mapping


def wilson(successes: int, total: int) -> list[float]:
    """95% Wilson score interval for a binomial share."""
    z = 1.959963984540054
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [float(centre - half), float(centre + half)]


def ratings_summary(found: dict, mapping: dict, verdict: dict[str, str], kappa: float) -> dict:
    by_key = {tuple(mapping[ident]): value for ident, value in verdict.items()}
    if set(by_key) != set(found):
        raise ValueError("the ratings do not cover the released variants")
    invalid = [key for key, value in by_key.items() if value == "invalid"]
    entries = [(key, accuracy) for key, entry in found.items() for _, accuracy in entry["entries"]]
    families = sorted({key[1] for key in found})
    return {
        "kappa": kappa,
        "variants": len(found),
        "counts": {name: list(by_key.values()).count(name) for name in ("valid", "doubtful", "invalid")},
        "invalid_share_interval": wilson(len(invalid), len(found)),
        "by_family": {
            family: {
                name: sum(1 for key, value in by_key.items() if key[1] == family and value == name)
                for name in ("valid", "doubtful", "invalid")
            }
            for family in families
        },
        "decay_entries": len(entries),
        "decay_entries_on_invalid": sum(1 for key, _ in entries if by_key[key] == "invalid"),
        "mean_variant_accuracy": {
            name: float(np.mean([accuracy for key, accuracy in entries if by_key[key] == name]))
            if any(by_key[key] == name for key, _ in entries)
            else None
            for name in ("valid", "doubtful", "invalid")
        },
        "models_lowered_by_invalid": [len(found[key]["entries"]) for key in sorted(invalid)],
        "verdict": "official variants carry invalid items"
        if wilson(len(invalid), len(found))[0] > FLOOR
        else "not shown",
    }


NULL_DRAWS = 10_000


def beta_prior(counts: np.ndarray, totals: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood beta-binomial prior (a, b) for correct counts of varying sample totals."""
    from scipy.optimize import minimize
    from scipy.special import betaln

    def loss(log_ab: np.ndarray) -> float:
        a, b = np.exp(log_ab)
        return -float(np.sum(betaln(a + counts, b + totals - counts) - betaln(a, b)))

    fit = minimize(loss, np.zeros(2), method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError(f"beta-binomial fit failed: {fit.message}")
    a, b = np.exp(fit.x)
    return float(a), float(b)


def row_noise(table: list[dict], rng: np.random.Generator) -> dict:
    """Per row, the share of noise-null drops at least the observed drop (true rate from the posterior given the base
    count, perturbed count binomial at that rate)."""
    base = np.asarray([float(row["base_accuracy"]) for row in table], dtype=float)
    n_base = np.asarray([int(row["n_base_predictions"]) for row in table], dtype=int)
    permuted = np.asarray([float(row["permuted_accuracy"]) for row in table], dtype=float)
    n_permuted = np.asarray([int(row["n_permuted_predictions"]) for row in table], dtype=int)
    counts = np.rint(base * n_base)
    a, b = beta_prior(counts, n_base.astype(float))
    rates = rng.beta(a + counts, b + n_base - counts, (NULL_DRAWS, len(table)))
    null_drop = base - rng.binomial(n_permuted, rates) / n_permuted
    p_values = (null_drop >= base - permuted - 1e-12).mean(axis=0)
    robust = np.asarray([bool(row["model_is_robust"]) for row in table], dtype=bool)
    share = float(np.mean(p_values[~robust] < 0.025))
    return {
        "prior": [a, b],
        "non_robust_p": p_values[~robust].tolist(),
        "robust_p": p_values[robust].tolist(),
        "non_robust_share_below_0025": share,
        "verdict": "official non-robust labels exceed noise" if share >= 0.8 else "partly noise",
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(p_values)
    count = len(p_values)
    adjusted = np.empty(count)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def val_holm(table: list[dict] | None = None, rng: np.random.Generator | None = None) -> dict:
    """Holm-adjusted validation-sample noise test over all rows, reporting the answer-preserving non-robust rows."""
    table = rows(VAL) if table is None else table
    noise = row_noise(table, np.random.default_rng(SEED) if rng is None else rng)
    non_robust = [row for row in table if not bool(row["model_is_robust"])]
    robust = [row for row in table if bool(row["model_is_robust"])]
    p_values = noise["non_robust_p"] + noise["robust_p"]
    families = [row["permutation_type"] for row in non_robust + robust]
    adjusted = holm(p_values)
    kept = [
        a
        for a, family, index in zip(adjusted, families, range(len(adjusted)), strict=True)
        if index < len(non_robust) and family != UNSOLVABLE
    ]
    return {
        "answer_preserving_non_robust": len(kept),
        "below_005_after_holm": int(sum(a < 0.05 for a in kept)),
        "adjusted_p": kept,
    }


def family_verdicts(summary: dict) -> dict:
    """Per family, the Wilson interval of the invalid share and whether the family carries invalid items."""
    out = {}
    for family, counts in summary["by_family"].items():
        total = sum(counts.values())
        interval = wilson(counts["invalid"], total)
        out[family] = {
            "variants": total,
            "invalid": counts["invalid"],
            "interval": interval,
            "verdict": "carries invalid items" if interval[0] > FLOOR else "not shown",
        }
    return out


def explained(table: list[dict], mapping: dict, verdict: dict[str, str]) -> list[bool]:
    """Per non-robust row, whether every released decay-causing variant of it is rated invalid."""
    by_key = {tuple(mapping[ident]): value for ident, value in verdict.items()}
    out = []
    for row in table:
        if bool(row["model_is_robust"]):
            continue
        items = [
            (row["problem_id"], item["permutation_type"], item["question"])
            for item in json.loads(row["permutations_causing_decay"] or "[]")
            if item["permutation_type"] != UNSOLVABLE
        ]
        out.append(bool(items) and all(by_key[key] == "invalid" for key in items))
    return out


def invalid_label_verdict(share: float) -> str:
    if share >= 0.5:
        return "official non-robust labels are mostly invalid perturbations"
    if share >= 0.2:
        return "partly invalid perturbations"
    return "not shown"


def noise_share(p_values: list[float], keep: list[bool]) -> dict:
    """Share of the kept non-robust rows with p < 0.025, with the registered verdict."""
    kept = [p for p, k in zip(p_values, keep, strict=True) if k]
    share = float(np.mean(np.asarray(kept) < 0.025)) if kept else float("nan")
    return {
        "rows": len(kept),
        "share_below_0025": share,
        "verdict": "official non-robust labels exceed noise" if share >= 0.8 else "partly noise",
    }


def agg_run(mapping: dict, ratings: tuple[dict, dict]) -> dict:
    table = rows(AGG)
    found = variants(table)
    verdict, kappa = combine(*ratings)
    summary = ratings_summary(found, mapping, verdict, kappa)
    flags = explained(table, mapping, verdict)
    share = float(np.mean(flags))
    noise = row_noise(table, np.random.default_rng(SEED))
    return {
        "ratings": summary,
        "families": family_verdicts(summary),
        "non_robust_rows": len(flags),
        "explained_by_invalid": int(sum(flags)),
        "explained_share": share,
        "label_verdict": invalid_label_verdict(share),
        "row_noise": {
            "prior": noise["prior"],
            "all": noise_share(noise["non_robust_p"], [True] * len(flags)),
            "not_explained": noise_share(noise["non_robust_p"], [not flag for flag in flags]),
        },
    }


DATASETS = {"sample-full": SAMPLE_FULL, "agg": AGG}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("sheets")
    write.add_argument("--dataset", choices=DATASETS, required=True)
    write.add_argument("--out", type=Path, required=True)
    write.add_argument("--mapping", type=Path, required=True)
    score = commands.add_parser("run")
    score.add_argument("--ratings", type=Path, nargs=2, required=True, help="each rater's {id: rating} file")
    score.add_argument("--mapping", type=Path, required=True)
    agg = commands.add_parser("agg-run")
    agg.add_argument("--ratings", type=Path, nargs=2, required=True, help="each rater's {id: rating} file")
    agg.add_argument("--mapping", type=Path, required=True)
    commands.add_parser("val-holm", help="Holm-adjusted noise test on val-sample (no rater files needed)")
    args = parser.parse_args()
    if args.command == "val-holm":
        print(json.dumps(val_holm(), indent=1))
        return
    if args.command == "agg-run":
        mapping = json.loads(args.mapping.read_text())
        ratings = tuple(json.loads(path.read_text()) for path in args.ratings)
        print(json.dumps(agg_run(mapping, ratings), indent=1))
        return
    found = variants(rows(DATASETS[args.dataset] if args.command == "sheets" else SAMPLE_FULL))
    if args.command == "sheets":
        parts, mapping = sheets(found, np.random.default_rng(SEED))
        args.out.mkdir(parents=True, exist_ok=True)
        for number, part in enumerate(parts, 1):
            (args.out / f"sheet-{number}.json").write_text(json.dumps(part, indent=1) + "\n")
        args.mapping.parent.mkdir(parents=True, exist_ok=True)
        args.mapping.write_text(json.dumps(mapping, indent=1) + "\n")
        print(len(found), "variants")
        return
    mapping = json.loads(args.mapping.read_text())
    first, second = (json.loads(path.read_text()) for path in args.ratings)
    verdict, kappa = combine(first, second)
    val_table = rows(VAL)
    print(
        json.dumps(
            {
                "ratings": ratings_summary(found, mapping, verdict, kappa),
                "val_row_noise": row_noise(val_table, np.random.default_rng(SEED)),
                "val_holm": val_holm(val_table, np.random.default_rng(SEED)),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
