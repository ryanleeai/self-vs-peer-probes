import json

import numpy as np
import pytest

from paper import official_audit as oa


def row(model, problem, items, original="orig"):
    return {
        "model_id": model,
        "problem_id": problem,
        "original_problem": original,
        "permutations_causing_decay": json.dumps(items),
    }


def item(family, text, accuracy):
    return {"permutation_type": family, "question": text, "variant_accuracy": accuracy}


def test_variants_merge_models_and_skip_the_unsolvable_family():
    table = [
        row("m1", "p", [item("typos", "t1", 0.2), item(oa.UNSOLVABLE, "x", 0.0)]),
        row("m2", "p", [item("typos", "t1", 0.4)]),
        row("m2", "q", [], original="other"),
    ]
    found = oa.variants(table)
    assert list(found) == [("p", "typos", "t1")]
    assert found[("p", "typos", "t1")]["entries"] == [("m1", 0.2), ("m2", 0.4)]
    with pytest.raises(ValueError, match="two original"):
        oa.variants([*table, row("m3", "p", [item("typos", "t2", 0.1)], original="changed")])


def test_sheets_hide_models_and_accuracies():
    found = {("p", "typos", f"t{i}"): {"original": "orig", "entries": [("m", 0.1)]} for i in range(7)}
    parts, mapping = oa.sheets(found, np.random.default_rng(0))
    shown = [entry for part in parts for entry in part]
    assert len(parts) == oa.SHEETS and len(shown) == 7
    assert all(set(entry) == {"id", "family", "original", "variant"} for entry in shown)
    assert {tuple(value) for value in mapping.values()} == set(found)


def test_wilson_interval():
    low, high = oa.wilson(10, 100)
    assert 0.05 < low < 0.1 < high < 0.18
    assert oa.wilson(0, 50)[0] == pytest.approx(0.0, abs=1e-12)


def test_ratings_summary_counts_entries_on_invalid_variants():
    found = {
        ("p", "typos", "a"): {"original": "o", "entries": [("m1", 0.0), ("m2", 0.1)]},
        ("p", "rename", "b"): {"original": "o", "entries": [("m1", 0.5)]},
    }
    mapping = {"w000": ["p", "typos", "a"], "w001": ["p", "rename", "b"]}
    out = oa.ratings_summary(found, mapping, {"w000": "invalid", "w001": "valid"}, 0.9)
    assert out["counts"] == {"valid": 1, "doubtful": 0, "invalid": 1}
    assert out["decay_entries"] == 3 and out["decay_entries_on_invalid"] == 2
    assert out["mean_variant_accuracy"]["invalid"] == pytest.approx(0.05)
    assert out["models_lowered_by_invalid"] == [2]
    with pytest.raises(ValueError, match="cover"):
        oa.ratings_summary(found, {"w000": ["p", "typos", "a"]}, {"w000": "valid"}, 1.0)


def test_row_noise_flags_large_drops_and_not_small_ones(monkeypatch):
    monkeypatch.setattr(oa, "NULL_DRAWS", 2000)
    table = [
        {
            "base_accuracy": "0.9",
            "n_base_predictions": "10",
            "permuted_accuracy": "0.1",
            "n_permuted_predictions": "10",
            "model_is_robust": False,
        },
        {
            "base_accuracy": "0.9",
            "n_base_predictions": "10",
            "permuted_accuracy": "0.8",
            "n_permuted_predictions": "10",
            "model_is_robust": False,
        },
        {
            "base_accuracy": "1.0",
            "n_base_predictions": "10",
            "permuted_accuracy": "1.0",
            "n_permuted_predictions": "70",
            "model_is_robust": True,
        },
    ]
    out = oa.row_noise(table, np.random.default_rng(0))
    assert out["non_robust_p"][0] < 0.025 < out["non_robust_p"][1]
    assert out["non_robust_share_below_0025"] == 0.5 and out["verdict"] == "partly noise"


def test_explained_needs_every_decay_variant_invalid():
    table = [
        row("m", "p", [item("domain", "a", 0.0), item("domain", "b", 0.0)]) | {"model_is_robust": False},
        row("m", "q", [item("distract", "c", 0.0)], original="o2") | {"model_is_robust": False},
        row("m", "r", [], original="o3") | {"model_is_robust": True},
    ]
    mapping = {"w0": ["p", "domain", "a"], "w1": ["p", "domain", "b"], "w2": ["q", "distract", "c"]}
    verdict = {"w0": "invalid", "w1": "doubtful", "w2": "invalid"}
    assert oa.explained(table, mapping, verdict) == [False, True]


def test_label_and_noise_verdicts():
    assert oa.invalid_label_verdict(0.5) == "official non-robust labels are mostly invalid perturbations"
    assert oa.invalid_label_verdict(0.3) == "partly invalid perturbations"
    assert oa.invalid_label_verdict(0.1) == "not shown"
    out = oa.noise_share([0.001, 0.5, 0.001], [True, False, True])
    assert out == {"rows": 2, "share_below_0025": 1.0, "verdict": "official non-robust labels exceed noise"}


def test_family_verdicts():
    summary = {
        "by_family": {
            "domain": {"valid": 50, "doubtful": 0, "invalid": 50},
            "typos": {"valid": 100, "doubtful": 0, "invalid": 0},
        }
    }
    out = oa.family_verdicts(summary)
    assert out["domain"]["verdict"] == "carries invalid items" and out["typos"]["verdict"] == "not shown"


def test_holm_and_val_holm():
    assert oa.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    table = [
        {
            "base_accuracy": "1.0",
            "n_base_predictions": "10",
            "permuted_accuracy": "0.0",
            "n_permuted_predictions": "10",
            "model_is_robust": False,
            "permutation_type": "typos",
        },
        {
            "base_accuracy": "1.0",
            "n_base_predictions": "10",
            "permuted_accuracy": "0.0",
            "n_permuted_predictions": "10",
            "model_is_robust": False,
            "permutation_type": oa.UNSOLVABLE,
        },
        {
            "base_accuracy": "0.8",
            "n_base_predictions": "10",
            "permuted_accuracy": "0.8",
            "n_permuted_predictions": "10",
            "model_is_robust": False,
            "permutation_type": "distract",
        },
        {
            "base_accuracy": "1.0",
            "n_base_predictions": "10",
            "permuted_accuracy": "1.0",
            "n_permuted_predictions": "70",
            "model_is_robust": True,
            "permutation_type": "typos",
        },
    ]
    out = oa.val_holm(table, np.random.default_rng(0))
    assert out["answer_preserving_non_robust"] == 2
    assert out["below_005_after_holm"] == 1
