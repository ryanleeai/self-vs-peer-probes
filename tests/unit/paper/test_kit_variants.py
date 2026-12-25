import json

import numpy as np
import pytest

from paper import kit_variants as kv


def row(problem, family, items, robust="False", decay=0.0, original="orig"):
    return {
        "problem_id": problem,
        "permutation_type": family,
        "original_problem": original,
        "model_is_robust": robust,
        "absolute_accuracy_decay": str(decay),
        "permutations_causing_decay": json.dumps(
            [{"permutation_type": f, "question": t, "variant_accuracy": a} for f, t, a in items]
        ),
    }


TABLE = [
    row("p", "OVERALL", [("domain", "frag", 0.0)]),
    row("p", "domain", [("domain", "frag", 0.0)], decay=0.9),
    row("p", "typos", [("typos", "full", 0.5), ("expert_no_solution", "x", 0.0)], decay=0.3),
    row("q", "OVERALL", [("domain", "frag2", 0.0)]),
    row("q", "distract", [("distract", "dist", 0.4)], decay=0.1),
    row("r", "OVERALL", [], robust="True"),
    row("q", "OVERALL", [("domain", "frag2", 0.0)]),
]


def test_decay_variants_pool_every_row_and_skip_the_unsolvable_family():
    found = kv.decay_variants(TABLE)
    assert set(found) == {
        ("p", "domain", "frag"),
        ("p", "typos", "full"),
        ("q", "domain", "frag2"),
        ("q", "distract", "dist"),
    }
    assert found[("p", "domain", "frag")]["accuracies"] == [0.0, 0.0]


def test_sheet_hides_accuracies_and_maps_every_variant():
    found = kv.decay_variants(TABLE)
    shown, mapping = kv.sheet(found, np.random.default_rng(0))
    assert all(set(entry) == {"id", "family", "original", "variant"} for entry in shown)
    assert {tuple(value) for value in mapping.values()} == set(found)
    assert sorted(mapping) == [f"x{i:03d}" for i in range(4)]


def test_verdicts():
    assert kv.share_verdict([0.1, 0.4]) == "mostly valid"
    assert kv.share_verdict([0.6, 0.9]) == "mostly invalid"
    assert kv.share_verdict([0.3, 0.7]) == "mixed"
    assert kv.label_verdict(0.5).startswith("official")
    assert kv.label_verdict(0.2) == "partly invalid perturbations"
    assert kv.label_verdict(0.1) == "not shown"


def test_support_counts_valid_variants_anywhere_in_the_file():
    verdict = {
        ("p", "domain", "frag"): "invalid",
        ("p", "typos", "full"): "valid",
        ("q", "domain", "frag2"): "invalid",
        ("q", "distract", "dist"): "valid",
    }
    out = kv.support(TABLE, verdict)
    assert out["non_robust"] == 3 and out["supported_rows"] == 3 and out["unsupported"] == 0
    assert out["non_robust_problems"] == 2 and out["unsupported_problems"] == 0
    assert out["supported"] == ["p", "q"]
    assert out["supported_with_family_decay"] == ["p"]


def test_run_merges_summary_and_per_family_ratings():
    summary = (
        {"w000": ["p", "domain", "frag"], "w001": ["q", "domain", "frag2"]},
        [{"w000": "invalid", "w001": "invalid"}] * 2,
    )
    per_family = (
        {"x000": ["p", "typos", "full"], "x001": ["q", "distract", "dist"]},
        [{"x000": "valid", "x001": "invalid"}, {"x000": "valid", "x001": "unsure"}],
    )
    out = kv.run(TABLE, summary, per_family)
    assert out["per_family"]["counts"] == {"valid": 1, "doubtful": 1, "invalid": 0}
    assert out["file"]["counts"] == {"valid": 1, "doubtful": 1, "invalid": 2}
    assert out["labels"]["supported"] == ["p"] and out["labels"]["unsupported"] == 2
    with pytest.raises(ValueError, match="cover"):
        kv.run(TABLE, summary, ({"x000": ["p", "typos", "full"]}, [{"x000": "valid"}] * 2))


def test_read_kit_rejects_another_file(tmp_path):
    path = tmp_path / "k.csv"
    path.write_text("a\n1\n")
    with pytest.raises(ValueError, match="pinned"):
        kv.read_kit(path)
