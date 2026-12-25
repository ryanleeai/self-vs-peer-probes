import numpy as np

from paper import equal_samples
from paper.self_knowledge import targets


def test_thin_keeps_bounds_and_other_fields():
    rows = [{"key": "a", "r1": [0, 16, 8], "dpo": [3, 8], "sft": [1, 8]}] * 200
    thinned = equal_samples.thin(rows, np.random.default_rng(0))
    counts = np.asarray([row["r1"] for row in thinned])
    assert (counts[:, 0] == 0).all() and (counts[:, 1] == 8).all()
    assert 3.5 < counts[:, 2].mean() < 4.5 and counts[:, 2].std() > 0
    assert thinned[0]["dpo"] == [3, 8] and rows[0]["r1"] == [0, 16, 8]


def test_targets_use_the_given_r1_sample_count():
    rows = [{"r1": [4, 4, 4], "dpo": [3, 8], "sft": [1, 8]}]
    eight = targets(rows, 8)["DeepSeek-R1-Distill-Qwen-7B"][0]
    sixteen = targets(rows)["DeepSeek-R1-Distill-Qwen-7B"][0]
    assert eight == np.log(4.5 / 4.5) and sixteen < eight
