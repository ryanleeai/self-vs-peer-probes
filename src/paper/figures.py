"""Figure 2 (`figure2.pdf`): the constructed Skywork robustness label's non-robust share at two generation caps
(first draw at 16k tokens and complete second draw at 98k tokens) against its selection-aware noise null.
"""

from __future__ import annotations

import argparse
from pathlib import Path

NON_ROBUST = "#eb6834"
INK = "#52514e"
# (draw and cap, observed non-robust share, null median, null 2.5%, null 97.5%) on the 139 valid problems
CAPS = (
    ("16k\nfirst", 0.245, 0.151, 0.094, 0.201),
    ("98k\nsecond", 0.108, 0.115, 0.072, 0.165),
)


def _style(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e6e5e0", linewidth=0.5)
    axis.set_axisbelow(True)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": "#0b0b0b"})
    return plt


def draw_label(out: Path) -> None:
    """Figure 2: the built label's non-robust share at each draw against its selection-aware noise null."""
    plt = _pyplot()
    fig, axis = plt.subplots(figsize=(2.6, 1.95))
    for position, (_, observed, median, low, high) in enumerate(CAPS):
        axis.plot([position, position], [low, high], color=INK, linewidth=2, solid_capstyle="round")
        axis.plot(position, median, marker="_", color=INK, markersize=10)
        axis.plot(position, observed, marker="D", color=NON_ROBUST, markersize=6, markeredgecolor="white")
    axis.set_xticks(range(len(CAPS)), [cap for cap, *_ in CAPS], fontsize=7)
    axis.set_xlim(-0.6, len(CAPS) - 0.4)
    axis.set_xlabel("generation cap and draw")
    axis.set_ylabel("non-robust share")
    axis.text(0.12, CAPS[0][1], "observed", fontsize=7, va="center", color=INK)
    axis.text(0.1, CAPS[0][3], "null 95%", fontsize=7, va="bottom", ha="left", color=INK)
    _style(axis)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="writes figure2.pdf here")
    args = parser.parse_args()
    draw_label(args.out_dir / "figure2.pdf")


if __name__ == "__main__":
    main()
