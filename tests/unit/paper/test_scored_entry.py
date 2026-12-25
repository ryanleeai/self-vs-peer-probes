import hashlib
import json

import numpy as np
import pytest

from paper import scored_entry as se

QWEN, SKYWORK = "Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B"


def row(model, problem, robust, effort="default"):
    return {"model_id": model, "problem": problem, "is_robust": robust, "reasoning_effort": effort}


def test_training_rows_keep_labelled_small_track_rows_sorted_by_problem():
    rows = [
        row(QWEN, "b", True),
        row(QWEN, "a", False),
        row(QWEN, "a", False),
        row(QWEN, "c", None),
        row("openai/gpt-oss-120b", "a", True, "high"),
        row(SKYWORK, "a", True),
    ]
    out = se.training_rows(rows)
    assert [r.problem for r in out[QWEN]] == ["a", "b"]
    assert [r.robust for r in out[QWEN]] == [False, True]
    assert out[QWEN][0].id == hashlib.sha256(f"{QWEN}\0a".encode()).hexdigest()
    assert [r.problem for r in out[SKYWORK]] == ["a"]
    assert set(out) == se.SMALL_TRACK


def test_training_rows_reject_conflicts_and_other_efforts():
    with pytest.raises(ValueError, match="conflicting"):
        se.training_rows([row(QWEN, "a", True), row(QWEN, "a", False)])
    with pytest.raises(ValueError, match="effort"):
        se.training_rows([row(QWEN, "a", True, "high")])


def write_features(directory, model, rows, vectors, revision="r"):
    (directory / se.slug(model)).mkdir(parents=True, exist_ok=True)
    features = [{"id": r.id, "vector": v.tolist()} for r, v in zip(rows, vectors, strict=True)]
    payload = {"model_id": model, "revision": revision, "features": features}
    (directory / se.slug(model) / "features.json").write_text(json.dumps(payload))


def test_fit_head_decisions_match_sklearn_and_compare_reads_them(tmp_path):
    rng = np.random.default_rng(0)
    robust = np.asarray([0, 1] * 6)
    vectors = rng.normal(size=(12, 5)) + robust[:, None]
    rows = {QWEN: [se.Row(f"id{i}", f"p{i}", bool(y)) for i, y in enumerate(robust)]}
    write_features(tmp_path, QWEN, rows[QWEN], vectors)
    refit = se.fit(tmp_path, rows)
    (probe,) = refit["probes"]
    assert probe["model_id"] == QWEN and probe["revision"] == "r" and len(probe["weights"]) == 5

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    standardized = StandardScaler().fit_transform(vectors)
    model = LogisticRegression(C=se.C, solver="liblinear", tol=1e-4, max_iter=1000, random_state=0)
    expected = model.fit(standardized, robust).decision_function(standardized) >= 0
    assert np.array_equal(se.decisions(probe, vectors), expected)

    same = se.compare(refit, {QWEN: dict(probe)}, tmp_path, rows)
    assert same == {QWEN: {"max_difference": 0.0, "same_decisions": True}}
    shifted = dict(probe, intercept=probe["intercept"] + 100.0)
    moved = se.compare(refit, {QWEN: shifted}, tmp_path, rows)[QWEN]
    assert moved["max_difference"] == pytest.approx(100.0) and not moved["same_decisions"]


def test_read_features_rejects_other_rows(tmp_path):
    rows = [se.Row("a", "p", True), se.Row("b", "q", False)]
    write_features(tmp_path, QWEN, rows[::-1], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="in order"):
        se.read_features(tmp_path, QWEN, rows)


def test_feature_difference_is_the_largest_absolute_gap(tmp_path):
    rows = {QWEN: [se.Row("a", "p", True), se.Row("b", "q", False)]}
    write_features(tmp_path / "one", QWEN, rows[QWEN], np.zeros((2, 3)))
    write_features(tmp_path / "two", QWEN, rows[QWEN], np.asarray([[0.0, 0.5, 0.0], [0.0, 0.0, -2.0]]))
    assert se.feature_difference(tmp_path / "one", tmp_path / "two", rows) == {QWEN: 2.0}
