import pytest

from paper import embedding_reader as er


def _minus(difference: float, low: float) -> dict:
    return {"difference": difference, "difference_interval": [low, difference + 0.02]}


STATES = {"olmo": dict.fromkeys(er.READERS, 0.35), "r1": dict.fromkeys(er.READERS, 0.30)}


def test_encoder_within_margin_reads_as_well():
    minus = {name: {r: _minus(0.02, -0.01) for r in er.READERS} for name in STATES}
    assert er.verdict({"olmo": 0.33, "r1": 0.28}, STATES, minus) == "generic encoder reads it as well"


def test_states_clearly_ahead_read_more():
    minus = {name: {r: _minus(0.10, 0.06) for r in er.READERS} for name in STATES}
    assert er.verdict({"olmo": 0.25, "r1": 0.20}, STATES, minus) == "reasoning-model states read more"


def test_one_reader_not_ahead_is_in_between():
    minus = {name: {r: _minus(0.10, 0.06) for r in er.READERS} for name in STATES}
    minus["r1"]["qwen"] = _minus(0.02, -0.01)
    assert er.verdict({"olmo": 0.25, "r1": 0.20}, STATES, minus) == "in between"


def _comparison(llama: float, encoder: float, low: float) -> dict:
    return {"spearman": [llama, encoder], "difference": llama - encoder, "difference_interval": [low, low + 0.05]}


def test_gate_passes_on_reproduced_values():
    comparisons = {"olmo": _comparison(0.331, 0.215, 0.09), "r1": _comparison(0.294, 0.195, 0.07)}
    er.gate(comparisons, {"olmo": 0.215, "r1": 0.195}, {"olmo": 0.331, "r1": 0.294})


def test_gate_raises_when_a_reader_moves():
    comparisons = {"olmo": _comparison(0.331, 0.215, 0.09), "r1": _comparison(0.294, 0.196, 0.07)}
    with pytest.raises(ValueError, match="r1"):
        er.gate(comparisons, {"olmo": 0.215, "r1": 0.195}, {"olmo": 0.331, "r1": 0.294})


def test_llama_ahead_on_both_residuals_reads_more():
    comparisons = {"olmo": _comparison(0.33, 0.22, 0.09), "r1": _comparison(0.29, 0.20, 0.07)}
    assert er.llama_verdict(comparisons) == "llama reader reads more"


def test_llama_interval_touching_zero_does_not_read_more():
    comparisons = {"olmo": _comparison(0.33, 0.22, 0.09), "r1": _comparison(0.29, 0.20, -0.01)}
    assert er.llama_verdict(comparisons) == "llama reader does not read more"
