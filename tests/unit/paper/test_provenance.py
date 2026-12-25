import numpy as np
import pytest

from paper import provenance as pv
from paper import self_knowledge as sk


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("42", "integer"),
        ("-7", "integer"),
        ("1,000", "integer"),
        ("$12$", "integer"),
        ("\\boxed{12}", "integer"),
        ("3.5", "decimal"),
        (".25", "decimal"),
        ("\\dfrac{3}{4}", "fraction"),
        ("-3/4", "fraction"),
        ("2\\sqrt{3}", "symbolic"),
        ("x^2+1", "symbolic"),
        ("\\frac{\\pi}{2}", "symbolic"),
        ("(1, 2)", "tuple"),
        ("[0, 1)", "tuple"),
        ("\\{1,2\\}", "tuple"),
        ("1, 3", "tuple"),
        ("\\left( 1,2 \\right)", "tuple"),
        ("\\text{12}", "integer"),
        ("", "other"),
        ("%", "other"),
    ],
)
def test_answer_type(answer, kind):
    assert pv.answer_type(answer) == kind


def test_merge_rare_folds_small_types_into_other():
    types = ["integer"] * 5 + ["decimal"] * 2 + ["symbolic"]
    assert pv.merge_rare(types, minimum=2) == ["integer"] * 5 + ["decimal"] * 2 + ["other"]


def test_features_one_hot_blocks():
    out = pv.features(["a", "a", "b"], ["integer", "tuple", "integer"])
    # 2 datasets + 2 types + 3 cells
    assert out.shape == (3, 7)
    assert (out.sum(axis=1) == 3).all()


def test_probe_both_matches_single_target_probes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 30))
    y = np.column_stack([x[:, 0] + rng.normal(size=120), x[:, 1] * 3 + rng.normal(size=120)])
    train, test = np.arange(90), np.arange(90, 120)
    both = pv.probe_both(x, y, train, test)
    for column in range(2):
        np.testing.assert_allclose(both[:, column], sk.probe(x, y[:, column], train, test), rtol=1e-6, atol=1e-8)


def test_out_of_fold_shapes_and_residualization():
    rng = np.random.default_rng(1)
    n = 200
    controls = rng.normal(size=(n, 2))
    group = rng.integers(0, 2, n)
    target = controls[:, 0] + 2.0 * group + rng.normal(size=n)
    provenance = pv.features([str(g) for g in group], ["integer"] * n)
    readers = {"r": np.column_stack([group, rng.normal(size=(n, 3))])}
    out = pv.out_of_fold(target, controls, provenance, readers)
    assert out["predicted"]["r"].shape == (n, 2)
    # the group effect is in the reference truth and removed from the residualized truth
    gap = lambda truth: truth[group == 1].mean() - truth[group == 0].mean()  # noqa: E731
    assert gap(out["reference"]) > 1.0 and abs(gap(out["residualized"])) < 0.3


def test_shared_verdict():
    reasoning = {r: 0.3 for r in pv.REASONING}
    reference = {"olmo": {**reasoning, "text": 0.2}, "r1": {**reasoning, "text": 0.2}}
    keep = {name: {**{r: 0.25 for r in pv.REASONING}, "text": 0.1} for name in reference}
    assert pv.shared_verdict(reference, keep) == "not provenance"
    lose = {"olmo": {**{r: 0.1 for r in pv.REASONING}, "text": 0.05}, "r1": keep["r1"]}
    assert pv.shared_verdict(reference, lose) == "mostly provenance"
    close_to_text = {name: {**{r: 0.25 for r in pv.REASONING}, "text": 0.22} for name in reference}
    assert pv.shared_verdict(reference, close_to_text) == "partly"


def test_self_verdict():
    small = {"difference": 0.01, "difference_interval": [-0.01, 0.025]}
    assert pv.self_verdict([small] * 4) == "null holds"
    assert pv.self_verdict([small, {"difference": 0.06, "difference_interval": [0.01, 0.1]}]) == "self advantage"
    assert pv.self_verdict([small, {"difference": 0.02, "difference_interval": [-0.01, 0.05]}]) == "inconclusive"


def test_within_skips_small_datasets():
    rng = np.random.default_rng(2)
    truth = rng.normal(size=600)
    out = pv.within(truth, truth, ["big"] * 550 + ["small"] * 50)
    assert out == {"big": pytest.approx(1.0)}
