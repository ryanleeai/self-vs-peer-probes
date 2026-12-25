import numpy as np
import pytest

from paper import team_checks as tc


def _probe_data(rng: np.random.Generator) -> dict:
    problems = 120
    groups = np.repeat(np.arange(problems), 2)
    shared = rng.normal(size=problems)[groups]
    label = (shared + rng.normal(scale=0.5, size=len(groups)) > 0).astype(int)
    states = np.column_stack([shared, rng.normal(size=(len(groups), 4))])
    other = np.column_stack([-shared, rng.normal(size=(len(groups), 4))])
    length = np.exp(rng.normal(4, 0.5, size=len(groups)))
    return {"label": label, "groups": groups, "states": states, "other": other, "length": length}


def test_shared_signal_gives_no_own_advantage_and_gain_beyond_length():
    report = tc.probe_checks(_probe_data(np.random.default_rng(1)))
    assert report["auroc"]["own"] > 0.75 and report["auroc"]["other"] > 0.75
    low, high = report["own_minus_other"]["interval"]
    assert low < 0 < high
    assert report["probe_beyond_length"]["interval"][0] > 0


def test_difficulty_baseline_absorbs_a_probe_that_reads_only_difficulty():
    data = _probe_data(np.random.default_rng(1))
    data["difficulty"] = data["states"][:, 0]
    report = tc.probe_checks(data)
    assert report["auroc"]["difficulty"] > 0.75
    assert report["probe_beyond_length"]["interval"][0] > 0
    low, high = report["probe_beyond_length_and_difficulty"]["interval"]
    assert low < 0.02 and high < 0.05


def test_without_difficulty_no_difficulty_keys():
    report = tc.probe_checks(_probe_data(np.random.default_rng(1)))
    assert "difficulty" not in report["auroc"] and "probe_beyond_length_and_difficulty" not in report


def test_noise_null_flags_real_drops_only():
    rng = np.random.default_rng(2)
    base = rng.integers(5, 9, 200)
    prior = (2.0, 1.0)
    same = rng.binomial(8, np.repeat((base / 8)[:, None], 3, axis=1))
    collapsed = np.zeros((200, 3), int)
    assert not tc.noise_null(base, same, 8, prior)["beyond_noise"]
    flagged = tc.noise_null(base, collapsed, 8, prior)
    assert flagged["beyond_noise"] and flagged["non_robust_share"] == 1.0
    assert flagged["smallest_flagged_excess"] > 0


def test_cap_share_counts_losses_matched_by_new_caps():
    base = np.array([8, 6])
    arms = np.array([[5, 8], [6, 2]])
    base_finished = np.array([8, 8])
    arms_finished = np.array([[6, 8], [8, 3]])
    # losses 3, 0, 0, 4; added caps 2, 0, 0, 5; matched 2 + 4
    assert tc.cap_share(base, arms, base_finished, arms_finished) == {"lost": 7, "matched": 6, "share": 6 / 7}
    no_loss = tc.cap_share(
        base,
        np.repeat(base[:, None], 2, axis=1),
        base_finished,
        np.repeat(base_finished[:, None], 2, axis=1),
    )
    assert no_loss == {"lost": 0, "matched": 0, "share": None}


def test_partial_label_block_fails(tmp_path):
    data = _probe_data(np.random.default_rng(3))
    path = tmp_path / "partial.npz"
    np.savez(path, **data, samples=8, base=np.array([8]))
    with pytest.raises(KeyError, match="missing"):
        tc.run(path)


def test_noise_null_matches_the_reports_null_on_its_design():
    from paper import own_robustness as orb

    rng = np.random.default_rng(4)
    base = rng.integers(5, 9, 150)
    arms = rng.binomial(8, np.repeat((base / 8)[:, None], 3, axis=1)) - rng.integers(0, 3, (150, 3))
    arms = np.clip(arms, 0, 8)
    prior = (0.432, 0.181)
    reported = orb.selection_aware_null(base, orb.max_drop(base, arms), prior, np.random.default_rng(tc.SEED))
    ours = tc.noise_null(base, arms, 8, prior)
    assert ours["non_robust_share"] == reported["non_robust_share"]["observed"]
    assert ours["null_median"] == reported["non_robust_share"]["null_median"]
    assert ours["null_interval"] == reported["non_robust_share"]["null_interval"]
