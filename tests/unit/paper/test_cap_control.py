import numpy as np

from paper import cap_control as cc


def records(key, base, arms, tokens=100):
    out = {key: {"correct": base, "tokens": [tokens] * 8}}
    for kind, value in zip(cc.orb.KINDS, arms, strict=True):
        out[f"{key}#{kind}"] = {"correct": value, "tokens": [tokens] * 8}
    return out


def test_labels_counts_and_capped_share():
    recs = {**records("a", 8, [8, 8, 8]), **records("b", 8, [2, 8, 8], tokens=cc.CAP)}
    counts = cc.arm_counts(recs, ["a", "b"])
    np.testing.assert_array_equal(counts, [[8, 8, 8, 8], [8, 2, 8, 8]])
    np.testing.assert_array_equal(cc.non_robust(counts), [0, 1])
    share = cc.capped_share(recs, ["a", "b"], cc.CAP)
    assert share["base"] == 0.5 and share["typo"] == 0.5


def test_paired_difference_and_verdict():
    first, second = np.array([1, 1, 0, 0]), np.array([0, 0, 0, 0])
    out = cc.paired_difference(first, second, np.random.default_rng(0))
    assert out["difference"] == 2 and out["interval"][0] >= 0
    assert cc.verdict({"observed": 0.25, "null_interval": [0.09, 0.2]}) == "cap effect"
    assert cc.verdict({"observed": 0.15, "null_interval": [0.09, 0.2]}) == "re-draw explains it"
    assert cc.verdict({"observed": 0.05, "null_interval": [0.09, 0.2]}) == "otherwise"
