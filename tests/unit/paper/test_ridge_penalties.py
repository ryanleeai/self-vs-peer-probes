import pytest

from paper import ridge_penalties as rp
from paper import self_knowledge as sk


def test_at_edge_names_readers_that_chose_an_end_of_the_grid():
    inner = float(sk.ALPHAS[5])
    penalties = {reader: [inner] * 5 for reader in rp.READERS}
    penalties["text"] = [float(sk.ALPHAS[-1])] * 5
    assert rp.at_edge(penalties) == []
    penalties["qwen"] = [inner, inner, float(sk.ALPHAS[-1]), inner, inner]
    penalties["olmo"] = [float(sk.ALPHAS[0])] + [inner] * 4
    assert rp.at_edge(penalties) == ["olmo", "qwen"]


def test_mismatches_reports_differences_beyond_the_tolerance():
    reference = {"olmo": 0.35, "text": 0.2}
    assert rp.mismatches({"olmo": 0.35 + 1e-7, "text": 0.2}, reference) == {}
    assert rp.mismatches({"olmo": 0.351, "text": 0.2}, reference) == {"olmo": pytest.approx(0.001)}


def test_mismatches_requires_the_same_readers():
    with pytest.raises(ValueError):
        rp.mismatches({"olmo": 0.35}, {"olmo": 0.35, "text": 0.2})
