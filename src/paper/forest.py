"""Figure 1 (`figure1.pdf`): self-minus-cross $\\Delta\\rho$ for the main test, the few-label statistic S, and the
positive controls, averaged over both lineages' targets where both apply, with the equivalence margin.
"""

from __future__ import annotations

import argparse
from pathlib import Path

INK = "#3b3a37"
AXIS = "#52514e"
MARGIN = 0.03
XLIM = (-0.004, 0.042)

# (group, label, (estimate, low, high))
ROWS = (
    ("main test", "Main test", (0.009, -0.0004, 0.019)),
    ("few training problems", "$S$, $n = 10$", (0.0034, 0.0004, 0.0065)),
    ("few training problems", "$S$, $n = 25$", (0.008, 0.004, 0.011)),
    ("few training problems", "$S$, $n = 50$", (0.009, 0.005, 0.013)),
    ("few training problems", "$S$, $n = 100$", (0.013, 0.009, 0.017)),
    ("few training problems", "$S$, $n = 200$", (0.014, 0.010, 0.019)),
    ("few training problems", "$S$, $n = 400$", (0.012, 0.007, 0.017)),
    ("few training problems", "$S$, $n = 1{,}600$", (0.010, 0.004, 0.016)),
    ("controls", "Planted signal", (0.025, 0.011, 0.040)),
    ("controls", "Implanted facts", (0.296, 0.252, 0.338)),
)


def draw(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": "#0b0b0b",
        }
    )
    fig, axis = plt.subplots(figsize=(5.5, 2.2))
    positions, groups, y = [], [], 0.0
    for index, (group, *_rest) in enumerate(ROWS):
        if index and group != ROWS[index - 1][0]:
            groups.append(y - 0.3)
            y += 0.4
        positions.append(y)
        y += 1.0
    axis.axvline(0, color="#a3a29c", linewidth=0.6, zorder=1)
    axis.axvline(MARGIN, color=AXIS, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    for row, (_, _, (estimate, low, high)) in zip(positions, ROWS, strict=True):
        if estimate > XLIM[1]:
            axis.plot(XLIM[1] - 0.0008, row, marker=">", color=INK, markersize=4.2, linestyle="", zorder=4)
            axis.text(XLIM[1] - 0.0018, row, f"{estimate:.2f}", ha="right", va="center", color=INK)
            continue
        axis.plot([low, high], [row, row], color=INK, linewidth=1.1, solid_capstyle="butt", zorder=3)
        axis.plot(
            estimate,
            row,
            marker="o",
            color=INK,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            linestyle="",
            zorder=4,
        )
    axis.set_yticks(positions, [label for _, label, _ in ROWS])
    axis.tick_params(axis="y", length=0, pad=4)
    for boundary in groups:
        axis.axhline(boundary, color="#d8d7d2", linewidth=0.5)
    axis.set_ylim(positions[-1] + 0.6, -1.4)
    axis.set_xlim(*XLIM)
    axis.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
    axis.set_xlabel(r"$\Delta\rho$ (self $-$ cross), 95% interval")
    axis.text(MARGIN - 0.0007, -1.0, "equivalence margin", ha="right", va="center", color=INK)
    axis.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(parser.parse_args().out)


if __name__ == "__main__":
    main()
