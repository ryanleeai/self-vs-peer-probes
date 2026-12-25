import numpy as np
from scipy.special import expit

from paper.noise_null import counts, fit_link, simulate, verdict


def test_fit_link_recovers_a_logistic_regression():
    rng = np.random.default_rng(0)
    factor = rng.normal(size=20_000)
    trials = np.full(20_000, 8.0)
    successes = rng.binomial(8, expit(0.5 + 1.5 * factor)).astype(float)
    a, b = fit_link(successes, trials, factor)
    assert abs(a - 0.5) < 0.05
    assert abs(b - 1.5) < 0.05


def rows(count, rng):
    difficulty = rng.normal(size=count)
    result = []
    for d in difficulty:
        p = expit(d)
        result.append(
            {
                "key": "k",
                "text": "t",
                "dpo": [int(rng.binomial(8, p)), 8],
                "sft": [int(rng.binomial(7, p)), 7],
                "r1": [int(rng.binomial(16, expit(d + shift))) for shift in (-1, 0, 1)],
            }
        )
    return result


def test_simulate_keeps_trials_and_shape():
    original = rows(500, np.random.default_rng(1))
    simulated, variances = simulate(original, seed=0)
    _, real_trials = counts(original)
    drawn, drawn_trials = counts(simulated)
    assert np.array_equal(real_trials, drawn_trials)
    assert (drawn <= drawn_trials).all()
    assert len(variances["real"]) == len(variances["simulated"]) == 5


def test_verdict_applies_the_fixed_criteria():
    assert verdict({"olmo": 0.35, "r1": 0.3}, {"olmo": 0.05, "r1": 0.1}) == "family-specific signal survives"
    assert verdict({"olmo": 0.35, "r1": 0.3}, {"olmo": 0.05, "r1": 0.2}) == "leftover difficulty explains most of it"
    assert verdict({"olmo": 0.35, "r1": 0.3}, {"olmo": 0.05, "r1": 0.12}) == "partly"


def test_calibrated_simulation_matches_the_real_variance():
    from paper.noise_null import counts
    from paper.self_knowledge import logit_rate

    original = rows(3000, np.random.default_rng(2))
    simulated, variances = simulate(original, seed=0, calibrated=True)
    real = np.asarray(variances["real"])
    assert np.allclose(variances["simulated"], real, rtol=0.1)
    assert np.allclose(logit_rate(*counts(original)).var(0), real)
