from paper import figures


def test_draw_label_writes_a_pdf(tmp_path):
    out = tmp_path / "figure2.pdf"
    figures.draw_label(out)
    assert out.stat().st_size > 1000


def test_caps_hold_the_registered_values():
    assert figures.CAPS[0][1:] == (0.245, 0.151, 0.094, 0.201)
    assert figures.CAPS[1][1:] == (0.108, 0.115, 0.072, 0.165)
    assert len(figures.CAPS) == 2
