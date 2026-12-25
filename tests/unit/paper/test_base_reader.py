from paper import base_reader as br

STATES = {"olmo": dict.fromkeys(br.READERS, 0.35), "r1": dict.fromkeys(br.READERS, 0.30)}


def _minus(low: float) -> dict:
    return {"difference": low + 0.02, "difference_interval": [low, low + 0.04]}


def test_base_within_margin_reads_as_well():
    minus = {name: {r: _minus(-0.01) for r in br.READERS} for name in STATES}
    assert br.verdict({"olmo": 0.33, "r1": 0.28}, STATES, minus) == "base model reads as well"


def test_clear_gap_with_every_interval_above_zero_adds():
    minus = {name: {r: _minus(0.05) for r in br.READERS} for name in STATES}
    assert br.verdict({"olmo": 0.25, "r1": 0.20}, STATES, minus) == "reasoning post-training adds"


def test_one_interval_touching_zero_is_in_between():
    minus = {name: {r: _minus(0.05) for r in br.READERS} for name in STATES}
    minus["r1"]["qwen"] = _minus(-0.001)
    assert br.verdict({"olmo": 0.25, "r1": 0.20}, STATES, minus) == "in between"
