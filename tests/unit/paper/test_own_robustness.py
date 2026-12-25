import json

import numpy as np
import pytest

from paper import own_robustness as orb


def record(key, correct, samples=8):
    return {"key": key, "correct": correct, "samples": samples}


def test_read_records_keeps_block_order_and_rejects_duplicates(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text(json.dumps(record("p2", 3)) + "\n")
    second.write_text(json.dumps(record("p1", 8)) + "\n")
    assert [row["key"] for row in orb.read_records([first, second])] == ["p2", "p1"]
    second.write_text(json.dumps(record("p2", 8)) + "\n")
    with pytest.raises(ValueError, match="more than one"):
        orb.read_records([first, second])


def test_read_records_rejects_other_sample_counts(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(record("p", 3, samples=4)) + "\n")
    with pytest.raises(ValueError, match="8 samples"):
        orb.read_records([path])


def test_eligible_needs_five_of_eight_and_keeps_order():
    assert orb.eligible([record("a", 5), record("b", 4), record("c", 8)]) == ["a", "c"]


def test_size_rounds_down_to_fifty_and_caps_at_available():
    assert orb.size(1000, 3600, [10.0, 20.0]) == 150  # 3600 * 0.15 / 3 = 180
    assert orb.size(120, 3600 * 100, [10.0]) == 100
    assert orb.size(1000, 100, [10.0]) == 0


def test_select_takes_eligible_problems_with_all_variants_in_order():
    base = [record(f"p{i}", 8 if i % 4 else 2) for i in range(200)]
    variants = [{"key": f"p{i}#{kind}"} for i in range(200) for kind in orb.KINDS if not (i == 1 and kind == "typo")]
    ready = [f"p{i}" for i in range(200) if i % 4 and i != 1]
    assert orb.select(base, variants, 1e9, [1.0]) == ready[:100]
    assert orb.select(base, variants, 3 * 50, [1.0]) == ready[:50]


def test_max_drop_and_labels():
    base = np.array([8, 8, 6, 5])
    arms = np.array([[8, 7, 8], [8, 6, 5], [6, 5, 4], [6, 7, 8]])
    drop = orb.max_drop(base, arms)
    np.testing.assert_allclose(drop, [0.125, 0.375, 0.25, -0.125])
    np.testing.assert_array_equal(orb.labels(drop), [np.nan, 1, 1, 0])
    np.testing.assert_array_equal(orb.labels(np.array([0.1, 0.24])), [0, np.nan])


def test_noise_null_is_zero_for_certain_problems_and_seeded():
    base = np.array([8, 8, 0])
    result = orb.noise_null(base, np.zeros(3), np.random.default_rng(0))
    assert result["non_robust_share"]["null_median"] == 0.0
    assert result["robust_share"]["observed"] == 1.0
    noisy = np.array([5, 6, 7, 5])
    first = orb.noise_null(noisy, np.full(4, 0.25), np.random.default_rng(0))
    second = orb.noise_null(noisy, np.full(4, 0.25), np.random.default_rng(0))
    assert first == second
    assert first["mean_max_drop"]["null_median"] > 0


def test_verdict():
    assert orb.verdict({"difference": 0.06, "difference_interval": [0.01, 0.1]}) == "self advantage"
    assert orb.verdict({"difference": 0.0, "difference_interval": [-0.02, 0.03]}) == "null supported"
    assert orb.verdict({"difference": 0.0, "difference_interval": [-0.05, 0.06]}) == "inconclusive"
    assert orb.verdict({"difference": -0.2, "difference_interval": [-0.3, -0.1]}) == "inconclusive"


def test_evaluate_finds_a_reader_that_carries_the_label(monkeypatch):
    monkeypatch.setattr(orb, "spearman_interval", _quick_interval)
    rng = np.random.default_rng(1)
    count = 200
    base = rng.integers(5, 9, count).astype(float)
    arms = np.clip(base[:, None] - rng.integers(0, 5, (count, 3)), 0, 8).astype(float)
    drop = orb.max_drop(base, arms)
    noise = rng.normal(size=(count, 6))
    readers = {
        "skywork": np.column_stack([drop + 0.01 * rng.normal(size=count), noise]),
        "olmo-think": noise,
        "text": rng.normal(size=(count, 4)),
    }
    result = orb.evaluate(base, arms, readers)
    assert result["spearman"]["skywork"] > 0.9
    assert result["verdict"] == "self advantage"
    assert set(result["self_minus"]) == {"olmo-think", "text"}
    assert result["labels"]["robust"] + result["labels"]["non_robust"] + result["labels"]["filtered"] == count


def _quick_interval(pairs, rng):
    from scipy.stats import spearmanr

    observed = [float(spearmanr(prediction, truth).statistic) for prediction, truth in pairs]
    difference = observed[0] - observed[1]
    return {
        "spearman": observed,
        "difference": difference,
        "difference_interval": [difference - 0.01, difference + 0.01],
    }


def test_beta_prior_recovers_a_known_prior():
    rng = np.random.default_rng(0)
    counts = rng.binomial(8, rng.beta(4.0, 2.0, 20000)).astype(float)
    a, b = orb.beta_prior(counts)
    assert abs(a / (a + b) - 4 / 6) < 0.01 and 3.0 < a < 5.0


def test_selection_aware_null_allows_regression_to_the_mean():
    rng = np.random.default_rng(1)
    base = np.full(500, 5.0)  # selected at the threshold
    drop = np.zeros(500)
    naive = orb.noise_null(base, drop, np.random.default_rng(0))
    aware = orb.selection_aware_null(base, drop, (2.0, 2.0), rng)
    assert aware["mean_max_drop"]["null_median"] > naive["mean_max_drop"]["null_median"]
