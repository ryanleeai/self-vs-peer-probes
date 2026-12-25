from paper import llama_reader as lr


def interval(difference, low, high):
    return {"difference": difference, "difference_interval": [low, high]}


STATES = {"olmo": {"a": 0.35, "b": 0.34, "c": 0.36}, "r1": {"a": 0.30, "b": 0.31, "c": 0.32}}


def test_reader_verdict():
    above = {"olmo": {r: interval(0.06, 0.01, 0.1) for r in "abc"}, "r1": {r: interval(0.06, 0.01, 0.1) for r in "abc"}}
    assert lr.reader_verdict({"olmo": 0.33, "r1": 0.29}, STATES, above) == "reads as well"
    assert lr.reader_verdict({"olmo": 0.29, "r1": 0.25}, STATES, above) == "reads less"
    straddle = {**above, "r1": {**above["r1"], "a": interval(0.06, -0.01, 0.1)}}
    assert lr.reader_verdict({"olmo": 0.29, "r1": 0.25}, STATES, straddle) == "in between"
    assert lr.reader_verdict({"olmo": 0.33, "r1": 0.25}, STATES, above) == "in between"


def test_data_verdict():
    assert lr.data_verdict(interval(0.06, 0.01, 0.1)) == "shared data carries family signal"
    assert lr.data_verdict(interval(0.04, 0.01, 0.07)) == "inconclusive"
    assert lr.data_verdict(interval(0.0, -0.02, 0.03)) == "no data advantage"
    assert lr.data_verdict(interval(0.0, -0.02, 0.031)) == "inconclusive"
