import numpy as np

from paper import reliability as rl


def test_split_conserves_counts_and_samples():
    rows = [
        {"key": "a", "dpo": [5, 7], "sft": [8, 8], "r1": [3, 16, 9]},
        {"key": "b", "dpo": [0, 6], "sft": [2, 8], "r1": [0, 0, 1]},
    ]
    first, second = rl.split_rows(rows, np.random.default_rng(0))
    for row, a, b in zip(rows, first, second, strict=True):
        for column in ("dpo", "sft"):
            assert a[column][0] + b[column][0] == row[column][0]
            assert a[column][1] + b[column][1] == row[column][1]
            assert 0 <= a[column][0] <= a[column][1]
        assert [x + y for x, y in zip(a["r1"], b["r1"], strict=True)] == row["r1"]
        assert all(0 <= x <= 8 for x in a["r1"] + b["r1"])


def test_step_up():
    assert rl.step_up(0.5) == 2 / 3
    assert rl.step_up(1.0) == 1.0
