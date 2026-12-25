import numpy as np

from paper import cap_rerun as cr


def test_reproducibility_compares_only_first_draw_finished_samples():
    first = {"a": {"tokens": [100, 16384, 200]}, "b": {"tokens": [300, 400, 16384]}}
    rerun = {"a": {"tokens": [100, 30000, 201]}, "b": {"tokens": [300, 400, 50000]}}
    out = cr.reproducibility(first, rerun)
    assert (out["compared"], out["same"]) == (4, 3)
    assert out["mode"] == "fresh draw"
    rerun["a"]["tokens"][2] = 200
    assert cr.reproducibility(first, rerun)["mode"] == "continuation"


def test_combine_prefers_rerun_records():
    first = {
        k: {"key": k, "v": "first"}
        for k in ["p", "p#typo", "p#rephrase", "p#distract", "q", "q#typo", "q#rephrase", "q#distract"]
    }
    rerun = {k: {"key": k, "v": "rerun"} for k in ["q", "q#typo", "q#rephrase", "q#distract"]}
    base, arms = cr.combine(["p", "q"], first, rerun)
    assert [row["v"] for row in base] == ["first", "rerun"]
    assert {row["v"] for row in arms[1]} == {"rerun"}


def test_selection_null_redraws_base_only_for_rerun_problems():
    base = np.full(400, 8.0)
    drop = np.zeros(400)
    rerun = np.arange(400) < 200
    out = cr.selection_null(base, drop, rerun, (1.0, 1.0), np.random.default_rng(0))
    fixed = cr.selection_null(base, drop, np.zeros(400, bool), (1.0, 1.0), np.random.default_rng(0))
    assert out["mean_max_drop"]["null_median"] < fixed["mean_max_drop"]["null_median"]
