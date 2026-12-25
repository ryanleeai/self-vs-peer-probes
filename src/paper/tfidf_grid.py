"""TF-IDF's ridge probe in the main test with a penalty grid extended past 100,000.

The fits are the main test's (``ridge_penalties.fits``) for the TF-IDF reader alone. The main test's grid is refitted
first and must reproduce the main test's TF-IDF Spearman; then the wider grid, extended once more if its largest
value is chosen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper import ridge_penalties as rp
from paper import self_knowledge as sk

GRID = np.logspace(-1, 7, 17)
EXTENDED = np.logspace(-1, 9, 21)


def at_top(penalties: list[float], grid: np.ndarray) -> bool:
    return any(np.isclose(value, grid[-1]) for value in penalties)


def margins(reference: dict[str, float], text: float) -> dict[str, float]:
    """Each Small-track reader's main-test Spearman minus the refitted TF-IDF's."""
    return {reader: reference[reader] - text for reader in sk.CHALLENGE}


def run(pool_path: Path, residual_name: str, reference: dict) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    readers = {"text": sk.text_features(rows)}
    target, controls = sk.design(rows)[residual_name]
    main_grid, _ = rp.fits(readers, target, controls)
    difference = main_grid["text"] - reference["spearman"]["text"]
    if abs(difference) > rp.TOLERANCE:
        raise ValueError(f"the main test's grid gives TF-IDF a Spearman {difference:+.2e} away from the main test's")
    grid = GRID
    spearman, penalties = rp.fits(readers, target, controls, grid)
    if at_top(penalties["text"], grid):
        grid = EXTENDED
        spearman, penalties = rp.fits(readers, target, controls, grid)
    return {
        "residual": residual_name,
        "grid": grid.tolist(),
        "extended": grid is EXTENDED,
        "at_top": at_top(penalties["text"], grid),
        "penalties": penalties["text"],
        "spearman": spearman["text"],
        "main_test_spearman": reference["spearman"]["text"],
        "margins": margins(reference["spearman"], spearman["text"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("residual", choices=sorted(sk.SELF))
    parser.add_argument("reference", type=Path, help="the main test's transfer result for this residual")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if reference["residual"] != args.residual:
        raise ValueError(f"the reference is for the {reference['residual']} residual")
    result = run(args.pool, args.residual, reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({key: result[key] for key in ("residual", "extended", "at_top", "penalties", "spearman")}))


if __name__ == "__main__":
    main()
