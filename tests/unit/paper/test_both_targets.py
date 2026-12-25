import numpy as np
import pytest

from paper import both_targets as bt


def synthetic(rng: np.random.Generator, count: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth = rng.normal(size=count)
    own = truth + rng.normal(scale=1.0, size=count)
    cross = truth + rng.normal(scale=1.5, size=count)
    return own, cross, truth


def test_mean_is_the_average_of_the_per_target_differences():
    rng = np.random.default_rng(1)
    result = bt.paired_mean_difference({"a": synthetic(rng), "b": synthetic(rng)}, np.random.default_rng(0), 200)
    per = [result["per_target"][name]["difference"] for name in ("a", "b")]
    assert result["mean"] == pytest.approx(np.mean(per))
    low, high = result["mean_interval"]
    assert low <= result["mean"] <= high
    for name in ("a", "b"):
        low, high = result["per_target"][name]["interval"]
        assert low <= result["per_target"][name]["difference"] <= high


def test_identical_readers_give_zero_with_a_degenerate_interval():
    rng = np.random.default_rng(2)
    own, _, truth = synthetic(rng)
    result = bt.paired_mean_difference({"a": (own, own, truth)}, np.random.default_rng(0), 50)
    assert result["mean"] == 0.0
    assert result["mean_interval"] == [0.0, 0.0]


def test_targets_must_share_problems():
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError):
        bt.paired_mean_difference({"a": synthetic(rng, 100), "b": synthetic(rng, 120)}, np.random.default_rng(0), 10)


def test_reproduction_gate_rounds_to_three_decimals():
    result = {"per_target": {"olmo": {"difference": 0.00587}, "r1": {"difference": 0.01270}}}
    assert bt.reproduced(result)
    result["per_target"]["r1"]["difference"] = 0.0141
    assert not bt.reproduced(result)
