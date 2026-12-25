import numpy as np
import pytest

from paper import self_knowledge as sk
from paper import tfidf_grid as tg


def test_grid_extends_the_main_tests_grid_upward():
    assert np.allclose(tg.GRID[: len(sk.ALPHAS)], sk.ALPHAS)
    assert tg.GRID[-1] == pytest.approx(1e7)
    assert np.allclose(tg.EXTENDED[: len(tg.GRID)], tg.GRID)
    assert tg.EXTENDED[-1] == pytest.approx(1e9)


def test_at_top_detects_the_largest_value_only():
    assert tg.at_top([1e5, float(tg.GRID[-1])], tg.GRID)
    assert not tg.at_top([1e5, 1e6], tg.GRID)


def test_margins_subtract_text_from_each_small_track_reader():
    reference = {reader: 0.3 for reader in (*sk.ANCESTORS, *sk.CHALLENGE)}
    assert tg.margins(reference, 0.2) == {reader: pytest.approx(0.1) for reader in sk.CHALLENGE}
