import json

import numpy as np

from paper.self_knowledge import (
    ANCESTORS,
    CHALLENGE,
    R1_SAMPLES,
    analyze,
    combine,
    key,
    logit_rate,
    transfer,
    transfer_verdict,
    unique_keys,
    verdict,
)


def test_key_drops_instruction_case_and_symbols():
    text = "Find $x$ if 2x = 6.  Let's think step by step and output the final answer within \\boxed{}."
    assert key(text) == "findxif2x6"


def test_unique_keys_drops_short_and_repeated_keys():
    long = "a" * 70
    rows = unique_keys([long + "x", long + "y", "b" * 70 + "!", "b" * 70, "short"])
    assert rows == {long + "x": 0, long + "y": 1}


def test_logit_rate_is_symmetric_and_finite_at_the_ends():
    values = logit_rate(np.array([0, 8]), np.array([8, 8]))
    assert np.isfinite(values).all()
    assert abs(values[0] + values[1]) < 1e-12


def result(difference, low, high):
    return {"difference": difference, "difference_interval": [low, high]}


def test_verdict_applies_the_fixed_criteria():
    assert verdict([result(0.08, 0.02, 0.14), result(0.06, 0.01, 0.1)], [0.06, 0.07]) == "pass"
    assert verdict([result(0.08, 0.02, 0.14), result(0.06, 0.01, 0.1)], [0.06, 0.01]) == "mixed"
    assert verdict([result(0.01, -0.02, 0.04), result(0.0, -0.03, 0.03)], [0.0, 0.0]) == "fail"
    assert verdict([result(0.01, 0.005, 0.02), result(0.01, 0.002, 0.025)], [0.0, 0.0]) == "fail"


def synthetic_pool(tmp_path, rng, count):
    shared, olmo_own, r1_own = rng.normal(size=(3, count))

    def counts(latent, samples):
        return rng.binomial(samples, 1 / (1 + np.exp(-latent)))

    rows = []
    words = [f"w{k}" for k in range(30)]
    for i in range(count):
        dpo = int(counts(shared[i] + olmo_own[i], 64))
        r1 = [int(counts(shared[i] + r1_own[i], R1_SAMPLES)) for _ in range(3)]
        text = " ".join(rng.choice(words, 6))
        rows.append({"key": f"k{i}", "text": text, "dpo": [dpo, 64], "sft": [dpo, 64], "r1": r1})
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return pool, rows, shared, olmo_own, r1_own


def save_states(tmp_path, rows, states):
    paths = {}
    for model, matrix in states.items():
        paths[model] = tmp_path / f"{model}.npz"
        np.savez(paths[model], keys=[row["key"] for row in rows], middle=matrix, final=matrix, middle_layer=1)
    return paths


def test_analyze_finds_model_specific_signal_in_each_models_own_states(tmp_path):
    rng = np.random.default_rng(0)
    pool, rows, shared, olmo_own, r1_own = synthetic_pool(tmp_path, rng, 400)
    noise = rng.normal(size=(len(rows), 6))
    states = {
        "olmo": np.column_stack([shared, olmo_own, noise[:, :2]]),
        "r1": np.column_stack([shared, r1_own, noise[:, 2:4]]),
    }
    out = analyze(pool, save_states(tmp_path, rows, states))
    assert out["olmo"]["self_advantage"]["difference"] > 0.2
    assert out["olmo"]["self_advantage"]["difference_interval"][0] > 0
    assert out["r1"]["self_advantage"]["difference"] > 0.1


def test_transfer_verdict_applies_the_fixed_criteria():
    assert transfer_verdict([result(0.06, 0.01, 0.1), result(0.0, -0.02, 0.02)], [[0.1] * 4, [0.1] * 4]) == (
        "self advantage"
    )
    assert transfer_verdict([result(0.0, -0.02, 0.02), result(0.01, -0.01, 0.03)], [[0.1] * 4, [0.1] * 4]) == (
        "null supported"
    )
    assert transfer_verdict(
        [result(0.0, -0.02, 0.02), result(0.01, -0.01, 0.03)], [[0.1] * 4, [0.1, 0.02, 0.1, 0.1]]
    ) == ("inconclusive")
    assert transfer_verdict([result(0.02, -0.01, 0.05), result(0.0, -0.02, 0.02)], [[0.1] * 4, [0.1] * 4]) == (
        "inconclusive"
    )


def test_transfer_detects_a_self_reader_that_alone_holds_its_lineages_signal(tmp_path):
    rng = np.random.default_rng(1)
    pool, rows, shared, olmo_own, r1_own = synthetic_pool(tmp_path, rng, 400)
    noise = rng.normal(size=(len(rows), 2 * len(ANCESTORS + CHALLENGE)))
    signal = {"olmo-think": olmo_own, "skywork": r1_own}
    states = {
        reader: np.column_stack([shared, signal.get(reader, rng.normal(size=len(rows))), noise[:, 2 * i : 2 * i + 2]])
        for i, reader in enumerate(ANCESTORS + CHALLENGE)
    }
    paths = save_states(tmp_path, rows, states)
    out = [transfer(pool, paths, name) for name in ("olmo", "r1")]
    assert out[0]["self"] == "olmo-think" and out[0]["cross"] == "skywork"
    assert out[0]["self_minus"]["skywork"]["difference_interval"][0] > 0
    assert combine(out) == "self advantage"
