import numpy as np

from paper import pool_artifacts as pa


def test_binned_has_a_linear_column_and_one_hot_bins():
    values = np.arange(100.0)
    out = pa.binned(values, 4)
    assert out.shape == (100, 5)
    np.testing.assert_allclose(out[:, 1:].sum(axis=1), 1)
    np.testing.assert_allclose(out[:, 1:].sum(axis=0), 25)
    assert out[0, 0] < 0 < out[-1, 0]


def test_residualizing_on_a_covariate_removes_what_it_explains():
    rng = np.random.default_rng(0)
    n = 600
    covariate = rng.normal(size=(n, 1))
    signal = rng.normal(size=n)
    target = 2.0 * covariate[:, 0] + signal
    controls = rng.normal(size=(n, 1))
    readers = {"covariate": covariate, "signal": signal[:, None]}
    out = pa.out_of_fold(target, controls, [covariate], readers)
    from scipy.stats import spearmanr

    def rho(name, k):
        return spearmanr(out["predicted"][name][:, k], out["truth"][:, k]).statistic

    assert rho("covariate", 0) > 0.7 and rho("covariate", 1) < 0.2
    assert rho("signal", 1) > 0.8
    assert spearmanr(out["covariate_reader"][:, 0], out["truth"][:, 0]).statistic > 0.7


def test_combine_maps_provenance_verdicts():
    def result(residual, ref, res, upper):
        readers = {r: ref for r in pa.pv.REASONING} | {"text": 0.2}
        resid = {r: res for r in pa.pv.REASONING} | {"text": 0.15}
        pair = {"difference": 0.0, "difference_interval": [-0.01, upper]}
        return {
            "residual": residual,
            "spearman": {"reference": readers, "set_a": resid},
            "self_minus_cross": {"set_a": {"small": pair, "parent": pair}},
        }

    good = pa.combine([result("olmo", 0.35, 0.33, 0.02), result("r1", 0.31, 0.28, 0.02)])
    assert good == {"shared": "not pool artifacts", "self": "null holds"}
    bad = pa.combine([result("olmo", 0.35, 0.10, 0.04), result("r1", 0.31, 0.28, 0.02)])
    assert bad == {"shared": "mostly pool artifacts", "self": "inconclusive"}
