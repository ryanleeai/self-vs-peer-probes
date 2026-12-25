import numpy as np

from paper import full_redraw as fr


def test_verdict_follows_the_registered_criteria():
    interval = [0.08, 0.19]
    assert fr.verdict({"observed": 0.20, "null_interval": interval}) == "fragility beyond noise"
    assert fr.verdict({"observed": 0.19, "null_interval": interval}) == "within noise"
    assert fr.verdict({"observed": 0.08, "null_interval": interval}) == "within noise"
    assert fr.verdict({"observed": 0.07, "null_interval": interval}) == "below the null"


def test_label_names_use_the_label_thresholds():
    drop = np.array([0.0, 1 / 8, 2 / 8, -1 / 8, 5 / 8])
    assert fr.label_names(drop) == ["robust", "in between", "non-robust", "robust", "non-robust"]


def test_crosstab_counts_first_by_second():
    table = fr.crosstab(["robust", "non-robust", "non-robust"], ["robust", "robust", "non-robust"])
    assert table["non-robust"] == {"robust": 1, "in between": 0, "non-robust": 1}
    assert table["robust"]["robust"] == 1
    assert sum(sum(row.values()) for row in table.values()) == 3


def test_non_robust_share():
    assert fr.non_robust_share(["robust", "non-robust", "in between", "non-robust"]) == 0.5
