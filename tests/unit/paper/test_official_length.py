import numpy as np

from paper import official_length as ol


def test_template_groups_number_only_variants():
    assert ol.template("Find 12 apples  and 3\npears.") == ol.template("Find 7 apples and 45 pears.")
    assert ol.template("Find 12 apples.") != ol.template("Find 12 pears.")


def test_resample_groups_keeps_groups_whole():
    groups = np.array(["a", "a", "a", "b", "c", "c"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        index = ol.resample_groups(groups, rng)
        drawn, counts = np.unique(groups[index], return_counts=True)
        sizes = {"a": 3, "b": 1, "c": 2}
        assert all(count % sizes[name] == 0 for name, count in zip(drawn, counts, strict=True))
        assert counts.sum() == len(index)


def test_interval_skips_single_class_draws_and_bounds_a_perfect_score():
    target = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.4])
    groups = np.array(["p", "p", "q", "q", "r", "r"])
    assert ol.interval(target, scores, groups, np.random.default_rng(0), draws=200) == [1.0, 1.0]


def test_verdicts():
    assert ol.verdicts([0.55, 0.9]) == ["length predicts the official training label"]
    assert ol.verdicts([0.4, 0.7]) == ["weaker than in the MATH file"]
    assert ol.verdicts([0.52, 0.7]) == [
        "length predicts the official training label",
        "weaker than in the MATH file",
    ]
    assert ol.verdicts([0.4, 0.8]) == ["not shown"]
