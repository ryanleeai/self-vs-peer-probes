"""What does Skywork-OR1-Math-7B's own robustness label measure?

The records are those of ``paper.own_robustness``: correct, finished and boxed counts
of ``SAMPLES`` samples per arm and per-sample token counts. Samples within an arm are exchangeable, so a random half of
an arm has a hypergeometric correct count given the arm's count; every split here draws halves that way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import own_robustness as orb
from paper.self_knowledge import ANCESTORS, BOOTSTRAPS, CHALLENGE, SEED, text_features

HALF = orb.SAMPLES // 2
PARTITIONS = 200
SHEETS = 2
WRITTEN = ("rephrase", "distract")
RATINGS = ("valid", "invalid", "unsure")
RELIABLE = 0.5
NOISE = 0.4
CROSS_UPPER = 0.15
BASE_READS = 0.15
PARTIAL_LOWER = 0.10


def halves(counts: np.ndarray, partitions: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Correct counts of two disjoint ``HALF``-sample halves of every arm, per partition.

    Both arrays have shape (partitions, *counts.shape).
    """
    counts = np.asarray(counts, int)
    first = rng.hypergeometric(counts, orb.SAMPLES - counts, HALF, size=(partitions, *counts.shape))
    return first, counts - first


def _pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis (NaN where either side is constant)."""
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(axis=-1) / np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))


def _ranks(values: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(values, axis=-1)


def _spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _pearson(_ranks(x), _ranks(y))


def statistics(first: np.ndarray, second: np.ndarray, full: np.ndarray) -> dict[str, float]:
    """R, G and B from halves (partitions, n, 1 + ARMS) and full counts (n, 1 + ARMS); column 0 is the base arm."""
    drop_first = (first[..., 0] - first[..., 1:].min(axis=-1)) / HALF
    drop_second = (second[..., 0] - second[..., 1:].min(axis=-1)) / HALF
    reliability = float(np.nanmean(_pearson(drop_first, drop_second)))
    arm_first = (first[..., :1] - first[..., 1:]) / HALF
    arm_second = (second[..., :1] - second[..., 1:]) / HALF
    arms = full.shape[1] - 1
    pairs = {
        (j, k): np.nanmean(_pearson(arm_first[..., j], arm_second[..., k])) for j in range(arms) for k in range(arms)
    }
    same = float(np.mean([pairs[(k, k)] for k in range(arms)]))
    cross = float(np.mean([value for (j, k), value in pairs.items() if j != k]))
    base_drop = second[..., 0] / HALF - full[None, :, 1:].min(axis=-1) / orb.SAMPLES
    base_reader = float(np.nanmean(_spearman(first[..., 0].astype(float), base_drop)))
    return {
        "split_half": reliability,
        "reliability": 2 * reliability / (1 + reliability),
        "same_arm": same,
        "cross_arm": cross,
        "same_minus_cross": same - cross,
        "base_reader": base_reader,
    }


NULL_DRAWS = 1000
NULL_PARTITIONS = 20


def noise_null(base: np.ndarray, prior: tuple[float, float], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """B and G under the selection-aware noise null: true rates from each problem's posterior given its base count,
    perturbed arms Bin(SAMPLES, rate), base halves from the observed count; one value per draw."""
    a, b = prior
    base = np.asarray(base, int)
    out: dict[str, list[float]] = {"base_reader": [], "cross_arm": []}
    for _ in range(NULL_DRAWS):
        rates = rng.beta(a + base, b + orb.SAMPLES - base)
        arms = rng.binomial(orb.SAMPLES, np.repeat(rates[:, None], orb.ARMS, axis=1))
        full = np.column_stack([base, arms])
        first, second = halves(full, NULL_PARTITIONS, rng)
        stats = statistics(first, second, full)
        out["base_reader"].append(stats["base_reader"])
        out["cross_arm"].append(stats["cross_arm"])
    return {name: np.asarray(values) for name, values in out.items()}


def length_prior(base: np.ndarray, tokens: np.ndarray) -> tuple[float, float, float]:
    """Beta-binomial regression of base counts on standardized log mean tokens: (intercept, slope, dispersion)."""
    from scipy.optimize import minimize
    from scipy.special import betaln, expit

    z = (np.log(tokens) - np.log(tokens).mean()) / np.log(tokens).std()

    def loss(theta: np.ndarray) -> float:
        mean = expit(theta[0] + theta[1] * z)
        phi = np.exp(theta[2])
        a, b = mean * phi, (1 - mean) * phi
        return -float(np.sum(betaln(a + base, b + orb.SAMPLES - base) - betaln(a, b)))

    fit = minimize(loss, np.array([1.0, 0.0, 1.0]), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6})
    if not fit.success:
        raise RuntimeError(f"beta-binomial regression failed: {fit.message}")
    return float(fit.x[0]), float(fit.x[1]), float(np.exp(fit.x[2]))


def length_null(base: np.ndarray, tokens: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Length's AUROC and partial Spearman under the noise null with true rates from the posterior given the base
    count and the length; one value per draw."""
    from scipy.special import expit

    intercept, slope, phi = length_prior(base, tokens)
    z = (np.log(tokens) - np.log(tokens).mean()) / np.log(tokens).std()
    mean = expit(intercept + slope * z)
    a, b = mean * phi + base, (1 - mean) * phi + orb.SAMPLES - base
    out: dict[str, list[float]] = {"auroc": [], "partial_spearman": []}
    for _ in range(NULL_DRAWS):
        rates = rng.beta(a, b)
        arms = rng.binomial(orb.SAMPLES, np.repeat(rates[:, None], orb.ARMS, axis=1))
        drop = orb.max_drop(base, arms)
        clear = orb.labels(drop)
        if len(set(clear[~np.isnan(clear)])) < 2:
            continue
        stats = length_statistics(tokens, base.astype(float), drop)
        out["auroc"].append(stats["auroc"])
        out["partial_spearman"].append(stats["partial_spearman"])
    return {name: np.asarray(values) for name, values in out.items()}


def length_null_verdict(observed: dict[str, float], null: dict[str, np.ndarray]) -> str:
    above = [observed[name] > np.percentile(null[name], 97.5) for name in ("auroc", "partial_spearman")]
    inside = [
        np.percentile(null[name], 2.5) <= observed[name] <= np.percentile(null[name], 97.5)
        for name in ("auroc", "partial_spearman")
    ]
    if all(above):
        return "length reads the label beyond noise"
    if all(inside):
        return "explained by noise"
    return "mixed"


def null_verdict(observed: float, null: np.ndarray) -> dict:
    low, high = np.percentile(null, [2.5, 97.5])
    if observed < low:
        verdict = "below the null"
    elif observed <= high:
        verdict = "explained by noise"
    else:
        verdict = "above the null"
    return {
        "observed": observed,
        "null_median": float(np.median(null)),
        "null_interval": [float(low), float(high)],
        "verdict": verdict,
    }


def length_statistics(tokens: np.ndarray, base: np.ndarray, drop: np.ndarray) -> dict[str, float]:
    """AUROC of mean base tokens for the non-robust label (clear-cut problems) and its partial Spearman with
    max_drop controlling for the base correct count."""
    from sklearn.metrics import roc_auc_score

    clear = orb.labels(drop)
    shown = ~np.isnan(clear)
    rank_tokens, rank_drop, rank_base = _ranks(tokens), _ranks(drop), _ranks(base)

    def residual(values: np.ndarray) -> np.ndarray:
        slope, intercept = np.polyfit(rank_base, values, 1)
        return values - (slope * rank_base + intercept)

    return {
        "auroc": float(roc_auc_score(clear[shown], tokens[shown])),
        "partial_spearman": float(_pearson(residual(rank_tokens), residual(rank_drop))),
    }


def intervals(
    first: np.ndarray, second: np.ndarray, full: np.ndarray, tokens: np.ndarray, rng: np.random.Generator
) -> dict:
    """Point estimates and 95% problem-bootstrap intervals of ``statistics`` and ``length_statistics``."""

    def all_statistics(index: np.ndarray) -> dict[str, float]:
        drop = orb.max_drop(full[index, 0], full[index, 1:])
        return {
            **statistics(first[:, index], second[:, index], full[index]),
            **length_statistics(tokens[index], full[index, 0].astype(float), drop),
        }

    count = full.shape[0]
    point = all_statistics(np.arange(count))
    draws = [all_statistics(rng.integers(0, count, size=(count,))) for _ in range(BOOTSTRAPS)]
    return {
        name: {"value": value, "interval": np.nanpercentile([draw[name] for draw in draws], [2.5, 97.5]).tolist()}
        for name, value in point.items()
    }


def verdicts(stats: dict) -> dict[str, str]:
    reliability = stats["reliability"]["interval"]
    if reliability[0] > RELIABLE:
        r = "reliable"
    elif reliability[1] < NOISE:
        r = "noise"
    else:
        r = "in between"
    cross = stats["cross_arm"]["interval"]
    if cross[1] < CROSS_UPPER and stats["same_minus_cross"]["interval"][0] > 0:
        g = "perturbation-specific"
    elif cross[0] > CROSS_UPPER:
        g = "problem-level trait"
    else:
        g = "inconclusive"
    base = stats["base_reader"]
    b = (
        "base accuracy reads the label"
        if (base["interval"][0] > 0 or base["interval"][1] < 0) and abs(base["value"]) >= BASE_READS
        else "not shown"
    )
    return {"R": r, "G": g, "B": b}


def length_verdict(stats: dict, best_reader_auroc: float) -> str:
    if stats["partial_spearman"]["interval"][0] > PARTIAL_LOWER and stats["auroc"]["interval"][0] > best_reader_auroc:
        return "length reads the label beyond base accuracy"
    return "not shown"


def truncation(base: list[dict], arms: list[list[dict]]) -> dict:
    """Share of lost correct answers (base minus arm, per perturbed arm) matched by added truncations."""
    lost = added = matched = 0
    for row, arm_rows in zip(base, arms, strict=True):
        for arm in arm_rows:
            loss = max(0, row["correct"] - arm["correct"])
            more = max(0, row["finished"] - arm["finished"])
            lost, added, matched = lost + loss, added + more, matched + min(loss, more)
    return {"lost": lost, "added_truncations": added, "matched": matched, "share": matched / lost}


def sheets(problems: dict[str, str], variants: dict[str, str], keys: list[str], rng: np.random.Generator):
    """Shuffled rater sheets of the model-written variants and the id → variant key mapping kept from raters."""
    rows = [(f"{key}#{kind}", kind, problems[key], variants[f"{key}#{kind}"]) for key in keys for kind in WRITTEN]
    order = rng.permutation(len(rows))
    mapping, shown = {}, []
    for number, index in enumerate(order):
        variant_key, kind, original, variant = rows[index]
        ident = f"v{number:03d}"
        mapping[ident] = variant_key
        shown.append({"id": ident, "kind": kind, "original": original, "variant": variant})
    return [list(part) for part in np.array_split(np.asarray(shown, dtype=object), SHEETS)], mapping


def combine(first: dict[str, str], second: dict[str, str]) -> tuple[dict[str, str], float]:
    """Per-variant verdict from two raters (invalid if both, doubtful if one says invalid or either unsure) and
    Cohen's kappa on the three ratings."""
    from sklearn.metrics import cohen_kappa_score

    if set(first) != set(second):
        raise ValueError("the raters rated different variants")
    if any(rating not in RATINGS for rating in [*first.values(), *second.values()]):
        raise ValueError(f"ratings must be one of {RATINGS}")
    ids = sorted(first)
    out = {}
    for ident in ids:
        pair = (first[ident], second[ident])
        if pair == ("invalid", "invalid"):
            out[ident] = "invalid"
        elif "invalid" in pair or "unsure" in pair:
            out[ident] = "doubtful"
        else:
            out[ident] = "valid"
    kappa = float(cohen_kappa_score([first[i] for i in ids], [second[i] for i in ids], labels=list(RATINGS)))
    return out, kappa


def subset(keys: list[str], verdict_by_variant: dict[str, str], strict: bool) -> list[bool]:
    """Problems with no invalid model-written variant (``strict``: and no doubtful one)."""
    bad = {"invalid", "doubtful"} if strict else {"invalid"}
    return [all(verdict_by_variant[f"{key}#{kind}"] not in bad for kind in WRITTEN) for key in keys]


def load(base_paths: list[Path], arm_paths: list[Path], chosen: Path) -> tuple[list[str], list[dict], list[list[dict]]]:
    keys = json.loads(chosen.read_text())
    base = {row["key"]: row for row in orb.read_records(base_paths)}
    arm = {row["key"]: row for row in orb.read_records(arm_paths)}
    return keys, [base[key] for key in keys], [[arm[f"{key}#{kind}"] for kind in orb.KINDS] for key in keys]


def counts(base: list[dict], arms: list[list[dict]]) -> np.ndarray:
    return np.asarray(
        [[row["correct"], *(arm["correct"] for arm in arm_rows)] for row, arm_rows in zip(base, arms, strict=True)]
    )


def audit(full: np.ndarray, tokens: np.ndarray, rng: np.random.Generator) -> dict:
    first, second = halves(full, PARTITIONS, rng)
    stats = intervals(first, second, full, tokens, rng)
    return {"problems": len(full), "statistics": stats, "verdicts": verdicts(stats)}


def run(
    problems: Path,
    base_paths: list[Path],
    arm_paths: list[Path],
    chosen: Path,
    states: Path,
    ratings: list[Path],
    mapping: Path,
) -> dict:
    from scipy.stats import spearmanr

    keys, base, arms = load(base_paths, arm_paths, chosen)
    full = counts(base, arms)
    tokens = np.asarray([np.mean(row["tokens"]) for row in base])
    drop = orb.max_drop(full[:, 0], full[:, 1:])
    readers = json.loads((chosen.parent / "result.json").read_text())["auroc"]
    best_reader = max(value for name, value in readers.items() if name != "text")
    out = {"all": audit(full, tokens, np.random.default_rng(SEED)), "truncation": truncation(base, arms)}
    out["all"]["length_verdict"] = length_verdict(out["all"]["statistics"], best_reader)
    out["best_reader_auroc"] = best_reader

    names = json.loads(mapping.read_text())
    first, second = (
        {names[ident]: rating for ident, rating in json.loads(path.read_text()).items()} for path in ratings
    )
    by_variant, kappa = combine(first, second)
    per_arm = {kind: (full[:, 0] - full[:, 1 + orb.KINDS.index(kind)]) / orb.SAMPLES for kind in WRITTEN}
    variant_drop = {f"{key}#{kind}": per_arm[kind][i] for i, key in enumerate(keys) for kind in WRITTEN}
    high = [v for v, d in variant_drop.items() if d >= orb.NON_ROBUST - 1e-12]
    low = [v for v, d in variant_drop.items() if d <= 1e-12]
    out["ratings"] = {
        "kappa": kappa,
        "counts": {name: list(by_variant.values()).count(name) for name in ("valid", "doubtful", "invalid")},
        "by_kind": {
            kind: {
                name: sum(1 for v, value in by_variant.items() if v.endswith(f"#{kind}") and value == name)
                for name in ("valid", "doubtful", "invalid")
            }
            for kind in WRITTEN
        },
        "invalid_share_high_drop": float(np.mean([by_variant[v] == "invalid" for v in high])),
        "invalid_share_no_drop": float(np.mean([by_variant[v] == "invalid" for v in low])),
        "high_drop_arms": len(high),
        "no_drop_arms": len(low),
    }

    records = orb.read_records(base_paths)
    prior = orb.beta_prior(np.asarray([row["correct"] for row in records], float))
    texts = {row["key"]: row["text"] for row in map(json.loads, problems.read_text().splitlines())}
    reader_features: dict = {}
    for name in (*ANCESTORS, *CHALLENGE):
        saved = np.load(states / f"{name}.npz")
        index = {key: i for i, key in enumerate(saved["keys"].tolist())}
        rows = [index[key] for key in keys]
        reader_features[name] = np.hstack([saved["middle"][rows], saved["final"][rows]])
    reader_features["text"] = text_features([{"text": texts[key]} for key in keys])
    for name, strict in (("valid", False), ("strict", True)):
        keep = np.asarray(subset(keys, by_variant, strict))
        part = audit(full[keep], tokens[keep], np.random.default_rng(SEED))
        part["fragility"] = orb.selection_aware_null(
            full[keep, 0].astype(float), drop[keep], prior, np.random.default_rng(SEED)
        )
        null = part["fragility"]["non_robust_share"]
        part["fragility_verdict"] = (
            "fragility exceeds noise on valid variants"
            if null["observed"] > null["null_interval"][1]
            else "not supported once invalid variants are removed"
        )
        predicted = orb.out_of_fold(drop[keep], {reader: values[keep] for reader, values in reader_features.items()})
        part["reader_spearman"] = {
            reader: float(spearmanr(values, drop[keep]).statistic) for reader, values in predicted.items()
        }
        out[name] = part
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("sheets", help="write the blind rater sheets and the id mapping")
    write.add_argument("--problems", type=Path, required=True)
    write.add_argument("--variants", type=Path, required=True)
    write.add_argument("--chosen", type=Path, required=True)
    write.add_argument("--out", type=Path, required=True, help="directory for sheet-<n>.json")
    write.add_argument("--mapping", type=Path, required=True)
    score = commands.add_parser("run")
    score.add_argument("--problems", type=Path, required=True)
    score.add_argument("--base", type=Path, nargs="+", required=True)
    score.add_argument("--arms", type=Path, nargs="+", required=True)
    score.add_argument(
        "--chosen",
        type=Path,
        required=True,
        help="chosen problem keys JSON (expects sibling result.json from paper.own_robustness run)",
    )
    score.add_argument("--states", type=Path, required=True)
    score.add_argument("--ratings", type=Path, nargs=2, required=True, help="each rater's {id: rating} file")
    score.add_argument("--mapping", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sheets":
        problems = {row["key"]: row["text"] for row in map(json.loads, args.problems.read_text().splitlines())}
        variants = {row["key"]: row["text"] for row in map(json.loads, args.variants.read_text().splitlines())}
        parts, mapping = sheets(problems, variants, json.loads(args.chosen.read_text()), np.random.default_rng(SEED))
        args.out.mkdir(parents=True, exist_ok=True)
        for number, part in enumerate(parts, 1):
            (args.out / f"sheet-{number}.json").write_text(json.dumps(part, indent=1) + "\n")
        args.mapping.parent.mkdir(parents=True, exist_ok=True)
        args.mapping.write_text(json.dumps(mapping, indent=1) + "\n")
    else:
        result = run(args.problems, args.base, args.arms, args.chosen, args.states, args.ratings, args.mapping)
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
