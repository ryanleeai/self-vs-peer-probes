import numpy as np
import pytest

from paper import nonlinear_reader as nr


def test_components_fit_on_train_only_and_skip_small_inputs(monkeypatch):
    monkeypatch.setattr(nr, "COMPONENTS", 3)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 6))
    train = np.arange(40)
    out = nr.components(features, train)
    assert out.shape == (50, 3)
    changed = features.copy()
    changed[40:] += 100.0  # test rows do not move the training-fold fit
    np.testing.assert_allclose(nr.components(changed, train)[:40], out[:40], atol=1e-8)
    small = rng.normal(size=(50, 2))
    assert nr.components(small, train).shape == (50, 2)


def test_mlp_reads_a_nonlinear_signal_that_ridge_misses(monkeypatch):
    from scipy.stats import spearmanr

    from paper import self_knowledge as sk

    monkeypatch.setattr(nr, "HIDDEN", 32)
    rng = np.random.default_rng(1)
    inputs = rng.normal(size=(1500, 4))
    target = inputs[:, 0] ** 2 + 0.1 * rng.normal(size=1500)
    train, test = np.arange(1200), np.arange(1200, 1500)
    penalties = (1e-3, 1.0, 1e4)
    predicted, penalty, errors = nr.mlp(inputs, target, train, test, penalties)
    assert len(errors) == len(penalties)
    assert penalty == penalties[int(np.argmin(errors))]
    linear = sk.probe(inputs, target, train, test)
    assert spearmanr(predicted, target[test]).statistic > spearmanr(linear, target[test]).statistic + 0.3


def _save(tmp_path, reader, truth, mlp, residual="olmo", grid=nr.GRID, chosen=(100.0,) * 5):
    path = tmp_path / f"{residual}-{reader}.npz"
    np.savez(
        path,
        residual=residual,
        reader=reader,
        penalties=np.asarray(grid),
        truth=truth,
        mlp=mlp,
        ridge=mlp + 0.1,
        chosen=np.asarray(chosen),
        errors=np.ones((5, len(grid))),
    )
    return path


def _readers():
    return [*nr.REASONING, "encoder"]


def test_summarize_matches_direct_statistics(tmp_path):
    from scipy.stats import spearmanr

    from paper import self_knowledge as sk

    rng = np.random.default_rng(2)
    truth = rng.normal(size=200)
    predictions = {name: truth + rng.normal(scale=1 + i, size=200) for i, name in enumerate(_readers())}
    paths = [_save(tmp_path, name, truth, values) for name, values in predictions.items()]
    out = nr.summarize(paths)
    assert out["residual"] == "olmo"
    assert out["spearman"]["mlp"]["skywork"] == pytest.approx(spearmanr(predictions["skywork"], truth).statistic)
    pair = next(iter(nr.PAIRS))  # the first pair consumes the bootstrap generator first, as in summarize
    expected = sk.spearman_interval(
        [(predictions[nr.PAIRS[pair]["olmo"]], truth), (predictions[nr.CROSS[pair]["olmo"]], truth)],
        np.random.default_rng(sk.SEED),
    )
    assert out["self_minus_cross"][pair] == expected
    assert out["penalties"]["encoder"] == [100.0] * 5


def test_summarize_rejects_missing_readers_and_differing_targets(tmp_path):
    rng = np.random.default_rng(3)
    truth = rng.normal(size=50)
    paths = [_save(tmp_path, name, truth, rng.normal(size=50)) for name in _readers()]
    with pytest.raises(ValueError, match="one file per reader"):
        nr.summarize(paths[:-1])
    paths[0] = _save(tmp_path, _readers()[0], truth + 1e-9, rng.normal(size=50))
    with pytest.raises(ValueError, match="targets differ"):
        nr.summarize(paths)


def test_at_edge_flags_the_largest_grid_value():
    inside = {"grid": [100.0, 300.0], "penalties": {"a": [100.0, 300.0 - 1], "b": [100.0]}}
    edge = {"grid": [100.0, 300.0], "penalties": {"a": [100.0], "b": [300.0]}}
    assert not nr.at_edge([inside])
    assert nr.at_edge([inside, edge])
