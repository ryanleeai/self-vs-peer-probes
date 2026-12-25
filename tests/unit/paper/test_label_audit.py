import numpy as np
import pytest

from paper import label_audit as la


def test_halves_split_each_count_into_two_disjoint_halves():
    counts = np.array([[0, 8, 5], [3, 4, 8]])
    first, second = la.halves(counts, 50, np.random.default_rng(0))
    assert first.shape == (50, 2, 3)
    np.testing.assert_array_equal(first + second, np.broadcast_to(counts, first.shape))
    assert first.min() >= 0 and first.max() <= la.HALF
    np.testing.assert_array_equal(first[:, 0, 0], 0)
    np.testing.assert_array_equal(first[:, 0, 1], la.HALF)


def _simulate(count, problem_effect, arm_effect, rng):
    """Counts with a base rate, a per-problem drop shared by all arms and a per-arm drop."""
    base_rate = rng.uniform(0.7, 1.0, count)
    shared = problem_effect * rng.uniform(0, 1, count)
    arm_rates = np.clip(base_rate[:, None] - shared[:, None] - arm_effect * rng.uniform(0, 1, (count, 3)), 0, 1)
    rates = np.column_stack([base_rate, arm_rates])
    return rng.binomial(8, rates)


def test_statistics_separate_problem_traits_from_arm_specific_drops():
    rng = np.random.default_rng(0)
    trait = _simulate(400, 0.8, 0.0, rng)
    first, second = la.halves(trait, 20, rng)
    shared = la.statistics(first, second, trait)
    assert shared["cross_arm"] > 0.3 and abs(shared["same_minus_cross"]) < 0.1
    specific = _simulate(400, 0.0, 0.8, rng)
    first, second = la.halves(specific, 20, rng)
    own = la.statistics(first, second, specific)
    assert abs(own["cross_arm"]) < 0.1 and own["same_arm"] > 0.3
    assert own["reliability"] > own["split_half"]


def test_disjoint_base_halves_remove_the_shared_base_error():
    rng = np.random.default_rng(1)
    rates = np.column_stack([np.full(2000, 0.75), np.full((2000, 3), 0.75)])
    noise = rng.binomial(8, rates)
    first, second = la.halves(noise, 10, rng)
    stats = la.statistics(first, second, noise)
    assert abs(stats["cross_arm"]) < 0.05
    assert abs(stats["base_reader"]) < 0.05


def test_length_statistics_reads_a_length_driven_label():
    rng = np.random.default_rng(2)
    tokens = rng.uniform(1000, 16000, 300)
    base = rng.integers(5, 9, 300).astype(float)
    drop = np.where(tokens > 9000, 0.5, 0.0) + 0.001 * rng.normal(size=300)
    out = la.length_statistics(tokens, base, drop)
    assert out["auroc"] > 0.95 and out["partial_spearman"] > 0.5


def test_verdicts_follow_the_registered_bounds():
    def stat(value, low, high):
        return {"value": value, "interval": [low, high]}

    stats = {
        "reliability": stat(0.7, 0.6, 0.8),
        "cross_arm": stat(0.0, -0.1, 0.1),
        "same_minus_cross": stat(0.3, 0.2, 0.4),
        "base_reader": stat(-0.3, -0.45, -0.15),
    }
    assert la.verdicts(stats) == {
        "R": "reliable",
        "G": "perturbation-specific",
        "B": "base accuracy reads the label",
    }
    stats["reliability"] = stat(0.2, 0.1, 0.35)
    stats["cross_arm"] = stat(0.4, 0.2, 0.6)
    stats["base_reader"] = stat(-0.1, -0.2, 0.05)
    assert la.verdicts(stats) == {"R": "noise", "G": "problem-level trait", "B": "not shown"}


def test_length_verdict():
    good = {"partial_spearman": {"interval": [0.2, 0.4]}, "auroc": {"interval": [0.6, 0.8]}}
    assert la.length_verdict(good, 0.561) == "length reads the label beyond base accuracy"
    good["auroc"]["interval"] = [0.55, 0.8]
    assert la.length_verdict(good, 0.561) == "not shown"


def test_truncation_counts_lost_answers_matched_by_added_truncations():
    base = [{"correct": 8, "finished": 8}, {"correct": 6, "finished": 7}]
    arms = [
        [{"correct": 5, "finished": 6}, {"correct": 8, "finished": 8}],
        [{"correct": 6, "finished": 4}, {"correct": 3, "finished": 6}],
    ]
    out = la.truncation(base, arms)
    assert out == {"lost": 6, "added_truncations": 6, "matched": 3, "share": 0.5}


def test_sheets_hide_keys_and_cover_every_written_variant():
    problems = {f"p{i}": f"problem {i}" for i in range(5)}
    variants = {f"p{i}#{kind}": f"{kind} {i}" for i in range(5) for kind in la.WRITTEN}
    parts, mapping = la.sheets(problems, variants, list(problems), np.random.default_rng(0))
    shown = [row for part in parts for row in part]
    assert len(parts) == la.SHEETS and len(shown) == 10
    assert set(mapping.values()) == set(variants)
    assert all(set(row) == {"id", "kind", "original", "variant"} for row in shown)
    assert all(variants[mapping[row["id"]]] == row["variant"] for row in shown)
    assert all("p" not in row["id"] for row in shown)


def test_combine_and_subset():
    first = {"a#rephrase": "invalid", "a#distract": "valid", "b#rephrase": "unsure", "b#distract": "valid"}
    second = {"a#rephrase": "invalid", "a#distract": "invalid", "b#rephrase": "valid", "b#distract": "valid"}
    verdict, kappa = la.combine(first, second)
    assert verdict == {
        "a#distract": "doubtful",
        "a#rephrase": "invalid",
        "b#distract": "valid",
        "b#rephrase": "doubtful",
    }
    assert -1 <= kappa <= 1
    assert la.subset(["a", "b"], verdict, strict=False) == [False, True]
    assert la.subset(["a", "b"], verdict, strict=True) == [False, False]
    with pytest.raises(ValueError, match="one of"):
        la.combine({"x": "maybe"}, {"x": "valid"})
    with pytest.raises(ValueError, match="different"):
        la.combine({"x": "valid"}, {"y": "valid"})


def test_noise_null_gives_base_reader_values_without_any_perturbation_effect(monkeypatch):
    monkeypatch.setattr(la, "NULL_DRAWS", 30)
    base = np.random.default_rng(3).integers(5, 9, 300)
    null = la.noise_null(base, (0.5, 0.2), np.random.default_rng(0))
    assert null["base_reader"].shape == (30,)
    assert null["cross_arm"].shape == (30,)
    out = la.null_verdict(-0.9, null["base_reader"])
    assert out["verdict"] == "below the null"
    assert (
        la.null_verdict(float(np.median(null["base_reader"])), null["base_reader"])["verdict"] == "explained by noise"
    )


def test_length_prior_recovers_a_length_effect():
    rng = np.random.default_rng(4)
    tokens = rng.uniform(1000, 16000, 3000)
    z = (np.log(tokens) - np.log(tokens).mean()) / np.log(tokens).std()
    rates = rng.beta(*(lambda m: (m * 20, (1 - m) * 20))(1 / (1 + np.exp(-(1.5 - 1.0 * z)))))
    base = rng.binomial(8, rates).astype(float)
    intercept, slope, phi = la.length_prior(base, tokens)
    assert abs(intercept - 1.5) < 0.2 and abs(slope + 1.0) < 0.2 and 10 < phi < 40


def test_length_null_and_verdict(monkeypatch):
    monkeypatch.setattr(la, "NULL_DRAWS", 20)
    rng = np.random.default_rng(5)
    tokens = rng.uniform(1000, 16000, 200)
    base = rng.integers(5, 9, 200).astype(float)
    null = la.length_null(base, tokens, rng)
    assert 0 < len(null["auroc"]) <= 20
    assert (
        la.length_null_verdict({"auroc": 2.0, "partial_spearman": 2.0}, null) == "length reads the label beyond noise"
    )
    middle = {name: float(np.median(values)) for name, values in null.items()}
    assert la.length_null_verdict(middle, null) == "explained by noise"
