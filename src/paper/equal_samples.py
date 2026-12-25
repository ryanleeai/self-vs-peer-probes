"""Does the self-advantage null survive equal sample counts per family?

Each problem's three R1-Distill counts are thinned from ``R1_SAMPLES`` to ``THINNED`` samples by a hypergeometric
draw, and `paper.self_knowledge.transfer` runs on the thinned pool for both residuals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paper.self_knowledge import ANCESTORS, CHALLENGE, R1_SAMPLES, SEED, SELF, combine, transfer

THINNED = 8


def thin(rows: list[dict], rng: np.random.Generator) -> list[dict]:
    """Rows whose ``r1`` counts are those of ``THINNED`` samples drawn without replacement from ``R1_SAMPLES``."""
    out = []
    for row in rows:
        counts = np.asarray(row["r1"])
        drawn = rng.hypergeometric(counts, R1_SAMPLES - counts, THINNED)
        out.append({**row, "r1": drawn.tolist()})
    return out


def run(pool_path: Path, states: Path, out: Path) -> dict:
    rows = [json.loads(line) for line in pool_path.read_text().splitlines()]
    out.mkdir(parents=True, exist_ok=True)
    thinned = out / "pool-thinned.jsonl"
    thinned.write_text("".join(json.dumps(row) + "\n" for row in thin(rows, np.random.default_rng(SEED))))
    paths = {reader: states / f"{reader}.npz" for reader in (*ANCESTORS, *CHALLENGE)}
    results = [transfer(thinned, paths, residual, THINNED) for residual in sorted(SELF)]
    return {"results": results, "verdict": combine(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("states", type=Path, help="directory with the six readers' <name>.npz")
    parser.add_argument("out", type=Path, help="directory for the thinned pool")
    args = parser.parse_args()
    print(json.dumps(run(args.pool, args.states, args.out), indent=1))


if __name__ == "__main__":
    main()
