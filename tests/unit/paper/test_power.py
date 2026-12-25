import numpy as np

from paper import power as pw


def test_unique_components_are_standardized_and_not_readable_from_the_other_state():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(400, 5))
    own = np.hstack([shared, rng.normal(size=(400, 5))])
    other = np.hstack([shared, rng.normal(size=(400, 5))])
    z = pw.unique_components(own, other, replicates=3)
    assert z.shape == (400, 3)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-9)
    # what the other state predicts is removed: its in-sample R^2 on each component is small
    design = np.hstack([other, np.ones((400, 1))])
    for r in range(3):
        residual = z[:, r] - design @ np.linalg.lstsq(design, z[:, r], rcond=None)[0]
        assert 1 - residual.var() / z[:, r].var() < 0.2


def test_planted_targets_layout():
    target = np.arange(10.0)
    components = np.ones((10, 2))
    columns, labels = pw.planted_targets(target, components)
    assert columns.shape == (10, 1 + len(pw.STRENGTHS) * 2)
    assert labels[0] == (0.0, -1) and labels[1] == (pw.STRENGTHS[0], 0)
    np.testing.assert_allclose(columns[:, 1] - target, pw.STRENGTHS[0] * target.std())


def result(difference, low, high):
    return {"difference": difference, "difference_interval": [low, high]}


def test_summary_and_verdict():
    labels = [(beta, r) for beta in pw.STRENGTHS for r in range(2)]
    strong = [result(0.06, 0.04, 0.08)] * len(labels)
    summary = pw.summarize(strong, labels)
    assert summary[str(pw.STRENGTHS[0])] == {"mean_difference": 0.06, "detection": 1.0, "false_equivalence": 0.0}
    assert pw.verdict({"olmo": summary, "r1": summary}) == "powered at the margin"
    weak = [result(0.035, -0.01, 0.028)] * len(labels)
    assert pw.verdict({"olmo": summary, "r1": pw.summarize(weak, labels)}) == "underpowered"
    tiny = [result(0.01, -0.01, 0.02)] * len(labels)
    assert pw.verdict({"olmo": pw.summarize(tiny, labels), "r1": summary}) == "powered at the margin"
