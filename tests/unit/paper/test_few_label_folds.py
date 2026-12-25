import numpy as np
import pytest
from scipy.stats import spearmanr

from paper import few_label_folds as fl
from paper import self_knowledge as sk


def _fold(rng: np.random.Generator, test: np.ndarray, draws: int = 3, budgets=fl.BUDGETS) -> fl.Fold:
    truth = np.round(rng.standard_normal((2, len(test))), 1)
    predictions = {
        budget: rng.standard_normal((1 if budget == fl.FULL else draws, 2, 2, len(test))) for budget in budgets
    }
    return fl.Fold(test=test, truth=truth, predictions=predictions)


def test_reader_order_matches_self_and_cross():
    for i, residual in enumerate(fl.RESIDUALS):
        assert sk.SELF[residual] == fl.READERS[i]
        assert sk.CROSS[residual] == fl.READERS[1 - i]


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    predictions = np.round(rng.standard_normal((4, 2, 2, 30)), 1)
    truth = np.round(rng.standard_normal((2, 30)), 1)
    rho = fl.spearman(predictions, truth)
    for d in range(4):
        for i in range(2):
            for j in range(2):
                expected = spearmanr(predictions[d, i, j], truth[i]).statistic
                assert rho[d, i, j] == pytest.approx(expected)


def test_per_target_is_self_minus_cross():
    rho = np.array([[0.40, 0.30], [0.25, 0.35]])
    assert fl.per_target(rho) == pytest.approx([0.10, 0.10])


def test_point_averages_draws_then_folds():
    rng = np.random.default_rng(1)
    folds = [_fold(rng, np.arange(0, 10)), _fold(rng, np.arange(10, 20))]
    observed = fl.point([folds], fl.BUDGETS)
    budget = fl.BUDGETS.index(25)
    expected = np.mean(
        [fl.per_target(fl.spearman(fold.predictions[25], fold.truth)).mean(axis=0) for fold in folds], axis=0
    )
    assert observed.shape == (1, len(fl.BUDGETS), 2, 2)
    assert fl.per_target(observed[0, budget]) == pytest.approx(expected)


def test_replicate_resamples_problems_shared_across_runs():
    rng = np.random.default_rng(2)
    run_a = [_fold(rng, np.arange(0, 10)), _fold(rng, np.arange(10, 20))]
    run_b = [_fold(rng, np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])), _fold(rng, np.arange(1, 20, 2))]
    sample = fl.replicate([run_a, run_b], fl.BUDGETS, np.random.SeedSequence(0))
    assert sample.shape == (2, len(fl.BUDGETS), 2, 2)
    assert not np.allclose(sample, fl.point([run_a, run_b], fl.BUDGETS))
    again = fl.replicate([run_a, run_b], fl.BUDGETS, np.random.SeedSequence(0))
    assert np.array_equal(sample, again)


def test_pooled_full_concatenates_folds():
    rng = np.random.default_rng(3)
    folds = [_fold(rng, np.arange(0, 10)), _fold(rng, np.arange(10, 20))]
    predictions = np.concatenate([fold.predictions[fl.FULL][0] for fold in folds], axis=-1)
    truth = np.concatenate([fold.truth for fold in folds], axis=-1)
    expected = spearmanr(predictions[0, 0], truth[0]).statistic - spearmanr(predictions[0, 1], truth[0]).statistic
    assert fl.pooled_full(folds)[0] == pytest.approx(expected)


def test_gate_rounds_to_three_decimals():
    assert fl.gate_holds(np.array([0.00588, 0.0131]))
    assert not fl.gate_holds(np.array([0.0049, 0.013]))


def test_verdicts_and_reading():
    assert fl.verdicts([0.01, 0.02]) == ["detected", "equivalent"]
    assert fl.verdicts([-0.01, 0.04]) == []
    small = {budget: {"verdicts": ["equivalent"]} for budget in fl.BUDGETS}
    assert fl.reading(small) == "not distinguishable from zero at any budget"
    small[fl.FULL] = {"verdicts": ["detected"]}
    assert fl.reading(small) == "not distinguishable from zero at any budget"
    small[200] = {"verdicts": ["detected", "equivalent"]}
    assert fl.reading(small).startswith("detected at some budget")


def test_draw_only_matches_the_earlier_interval():
    rng = np.random.default_rng(4)
    fold = _fold(rng, np.arange(0, 20), draws=5)
    s = fl.per_target(fl.spearman(fold.predictions[25], fold.truth)).mean(axis=-1)
    half = 1.96 * s.std(ddof=1) / np.sqrt(5)
    result = fl.draw_only(fold, 25)
    assert result["interval"] == pytest.approx([s.mean() - half, s.mean() + half])


def test_load_returns_views_of_one_array_per_key(tmp_path):
    rng = np.random.default_rng(5)
    path = tmp_path / "run.npz"
    drawn = rng.standard_normal((5, len(fl.BUDGETS) - 1, 2, 2, 2, 4))
    full = rng.standard_normal((5, 1, 2, 2, 4))
    np.savez(path, tests=np.arange(20).reshape(5, 4), truths=rng.standard_normal((5, 2, 4)), drawn=drawn, full=full)
    folds = fl.load(path, fl.BUDGETS)
    assert np.array_equal(folds[3].predictions[200], drawn[3, fl.BUDGETS.index(200)])
    assert np.array_equal(folds[4].predictions[fl.FULL], full[4])
    bases = {id(fold.predictions[budget].base) for fold in folds for budget in fl.BUDGETS if budget != fl.FULL}
    assert len(bases) == 1


def test_load_reads_a_smallest_run_without_the_full_budget(tmp_path):
    rng = np.random.default_rng(6)
    path = tmp_path / "smallest.npz"
    drawn = rng.standard_normal((5, 1, 2, 2, 2, 4))
    np.savez(path, tests=np.arange(20).reshape(5, 4), truths=rng.standard_normal((5, 2, 4)), drawn=drawn)
    folds = fl.load(path, fl.SMALLEST)
    assert list(folds[2].predictions) == [10]
    assert np.array_equal(folds[2].predictions[10], drawn[2, 0])
    with pytest.raises(ValueError, match="drawn budgets"):
        fl.load(path, (10, 25))


def test_replicate_shares_its_problem_resample_across_budget_sets():
    rng = np.random.default_rng(7)
    tests = [np.arange(0, 10), np.arange(10, 20)]
    main = [_fold(rng, test, draws=1) for test in tests]
    smallest = [fl.Fold(test=fold.test, truth=fold.truth, predictions={10: fold.predictions[25]}) for fold in main]
    seed = np.random.SeedSequence(3)
    full = fl.replicate([main], fl.BUDGETS, seed)[:, fl.BUDGETS.index(25)]
    alone = fl.replicate([smallest], fl.SMALLEST, seed)[:, 0]
    assert np.array_equal(full, alone)


def test_spearman_rejects_constant_predictions():
    with pytest.raises(ValueError, match="undefined"):
        fl.spearman(np.ones((1, 2, 2, 5)), np.arange(10.0).reshape(2, 5))


def test_share_divides_s_by_the_mean_spearman():
    rho = np.array([[0.40, 0.30], [0.25, 0.35]])
    assert fl.share(rho) == pytest.approx(0.10 / 0.325)


def test_same_folds_needs_identical_tests_and_close_residuals():
    rng = np.random.default_rng(8)
    main = [_fold(rng, np.arange(0, 10)), _fold(rng, np.arange(10, 20))]
    close = [fl.Fold(test=f.test, truth=f.truth + 1e-12, predictions={}) for f in main]
    assert fl.same_folds(close, main)
    far = [fl.Fold(test=f.test, truth=f.truth + 1e-6, predictions={}) for f in main]
    assert not fl.same_folds(far, main)
    moved = [fl.Fold(test=f.test[::-1], truth=f.truth, predictions={}) for f in main]
    assert not fl.same_folds(moved, main)


def test_readable_and_the_smallest_reading():
    intervals = np.array([[[0.01, 0.02], [0.03, 0.01]], [[0.1, 0.1], [0.1, 0.1]]])
    assert fl.readable(intervals)
    intervals[0, 1, 0] = -0.001
    assert not fl.readable(intervals)
    assert fl.smallest_reading(False, ["detected", "equivalent"]).startswith("not readable")
    assert fl.smallest_reading(True, ["equivalent"]).startswith("readable and equivalent")
    assert fl.smallest_reading(True, ["detected"]).startswith("readable, not equivalent")
