import json

import numpy as np
import pytest

from paper import implanted as im


def test_facts_are_unique_balanced_and_reproducible():
    rows = im.facts(200, seed=0)
    names = [r["entity"] for r in rows] + [r["answer"] for r in rows]
    assert len(set(names)) == 400
    assert sum(r["trained"] for r in rows) == 100
    assert rows == im.facts(200, seed=0)
    assert all(0 <= r["relation"] < len(im.RELATIONS) for r in rows)


def test_every_relation_has_six_statements_and_four_questions_with_slots():
    for relation in im.RELATIONS:
        assert len(relation["statements"]) == 6 and len(relation["questions"]) == 4
        assert all("{e}" in s and "{a}" in s for s in relation["statements"])
        assert all("{e}" in q and "{a}" not in q for q in relation["questions"])
        assert relation["statements"][0].startswith("The ")


def test_training_examples_cover_only_trained_facts_and_never_the_test_question():
    rows = im.facts(50, seed=1)
    examples = im.training_examples(rows)
    trained = {r["key"] for r in rows if r["trained"]}
    assert {e["key"] for e in examples} == trained
    assert len(examples) == len(trained) * (6 + im.TRAIN_QUESTIONS)
    by_key = {r["key"]: r for r in rows}
    for example in examples:
        if "messages" in example:
            fact = by_key[example["key"]]
            assert example["messages"][0]["content"] != im.question(fact)
            assert example["messages"][1]["content"].endswith(f"</think>\n{fact['answer']}.")
    texts = json.dumps(examples)
    assert all(r["answer"] not in texts for r in rows if not r["trained"])


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("<think>\nhmm\n</think>\nThe capital is Tarsk.", True),
        ("<think>Tarsk?</think> I do not know.", False),
        ("The capital is Tarsk.", False),
        ("<think>x</think> TARSK", True),
        ("<think>x</think> Tarskville", False),
    ],
)
def test_correct(output, expected):
    assert im.correct(output, "Tarsk") is expected


def test_rates_and_gate():
    rows = [{"key": "a", "answer": "Tarsk"}, {"key": "b", "answer": "Velo"}]
    good, bad = "<think>x</think> Tarsk", "<think>x</think> no idea"
    records = [{"key": "a", "outputs": [good] * 6 + [bad] * 2}, {"key": "b", "outputs": [bad] * 8}]
    counts = im.rates(records, rows)
    assert counts.tolist() == [6, 0]
    out = im.gate(counts, np.zeros(2, int), np.array([True, False]))
    assert out["passed"] and out["accuracy"]["implanted_trained"] == 0.75
    assert not im.gate(np.array([1, 0]), np.zeros(2, int), np.array([True, False]))["passed"]
    with pytest.raises(ValueError, match="cover"):
        im.rates(records[:1], rows)


def test_verdict():
    big = {"difference": 0.2, "difference_interval": [0.1, 0.3]}
    small = {"difference": 0.0, "difference_interval": [-0.02, 0.02]}
    mid = {"difference": 0.03, "difference_interval": [0.0, 0.06]}
    assert im.verdict(big, big) == "the test detects implanted privileged access"
    assert im.verdict(small, big) == "not detected"
    assert im.verdict(mid, big) == "partly"
    assert im.verdict(big, small) == "partly"


def test_consistency_is_per_layer_and_needs_both(tmp_path):
    rng = np.random.default_rng(0)
    keys = np.array(["a", "b", "c"])
    middle, final = rng.normal(size=(3, 8)), rng.normal(size=(3, 8))
    np.savez(tmp_path / "one.npz", keys=keys, middle=middle, final=final)
    np.savez(tmp_path / "same.npz", keys=keys, middle=2 * middle, final=final + 1e-6)
    np.savez(tmp_path / "off.npz", keys=keys, middle=middle, final=rng.normal(size=(3, 8)))
    assert im.consistency(tmp_path / "one.npz", tmp_path / "same.npz")["passed"]
    off = im.consistency(tmp_path / "one.npz", tmp_path / "off.npz")
    assert not off["passed"] and off["median_cosine"]["middle"] == pytest.approx(1.0)
    np.savez(tmp_path / "other.npz", keys=keys[::-1], middle=middle, final=final)
    with pytest.raises(ValueError):
        im.consistency(tmp_path / "one.npz", tmp_path / "other.npz")


def test_taught_verdict_and_demeaned():
    hit, miss = (
        {"difference": 0.06, "difference_interval": [0.01, 0.1]},
        {"difference": 0.0, "difference_interval": [-0.03, 0.03]},
    )
    assert im.taught_verdict(hit, hit) == "self reads learning degree"
    assert im.taught_verdict(miss, hit) == "no self-advantage for learning degree"
    assert im.taught_verdict(hit, miss) == "inconclusive"
    out = im.demeaned(np.array([1.0, 3.0, 10.0, 20.0]), np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(out, [-1, 1, -5, 5])
