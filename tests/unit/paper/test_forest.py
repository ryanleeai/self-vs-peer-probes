from paper import forest


def test_draw_writes_a_pdf(tmp_path):
    out = tmp_path / "forest.pdf"
    forest.draw(out)
    assert out.stat().st_size > 1000


def test_every_interval_contains_its_estimate():
    for _, _, (estimate, low, high) in forest.ROWS:
        assert low <= estimate <= high
