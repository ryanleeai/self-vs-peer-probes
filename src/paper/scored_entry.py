"""Refit the scored Small-track entry's heads from the pinned training snapshot.

The entry's archive (``small-track.zip``) holds one linear head per Small-track checkpoint in ``probe.json`` and the
encoder that Codabench runs (``small_track.runtime.Encoder``). ``encode`` (GPU) runs that encoder, from the extracted
archive, on each checkpoint's labelled training rows of ``train-main-v2``. ``fit`` (CPU) fits each head on the
standardized features and writes the heads in the archive's ``probe.json`` format. ``compare`` measures how far
refit heads are from the archived ones, and ``features`` how far two encodings are from each other.

A features directory holds ``<model id with / as -->/features.json``: ``{"model_id", "revision", "features": [{"id",
"vector"}, ...]}``, one entry per training row in the order of ``training_rows``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper.official_length import SMALL_TRACK
from paper.official_length import rows as snapshot_rows

ARCHIVE_SHA256 = "fb76eca0c360356d119c0af9b15ecc9ad556ca2f80c15b4e11689cfda44646eb"
C = 0.001
FIELDS = ("center", "scale", "weights", "intercept")


@dataclass(frozen=True)
class Row:
    id: str
    problem: str
    robust: bool


def training_rows(rows: list[dict]) -> dict[str, list[Row]]:
    """Each Small-track checkpoint's labelled rows, one per problem, sorted by problem."""
    by_model: dict[str, dict[str, Row]] = {model: {} for model in sorted(SMALL_TRACK)}
    for row in rows:
        if row["model_id"] not in SMALL_TRACK or row["is_robust"] is None:
            continue
        if row["reasoning_effort"] != "default":
            raise ValueError(f"{row['model_id']} has a labelled row at reasoning effort {row['reasoning_effort']}")
        model, problem = row["model_id"], row["problem"]
        entry = Row(hashlib.sha256((model + "\0" + problem).encode()).hexdigest(), problem, bool(row["is_robust"]))
        if by_model[model].setdefault(problem, entry) != entry:
            raise ValueError(f"{model} has conflicting labels for one problem")
    return {model: [problems[key] for key in sorted(problems)] for model, problems in by_model.items()}


def slug(model: str) -> str:
    return model.replace("/", "--")


def read_features(directory: Path, model: str, rows: list[Row]) -> tuple[str, np.ndarray]:
    """The checkpoint revision and the feature matrix of ``rows``, checked against the rows' ids."""
    saved = json.loads((directory / slug(model) / "features.json").read_text())
    if saved["model_id"] != model:
        raise ValueError(f"{directory / slug(model)} holds features of {saved['model_id']}")
    if [feature["id"] for feature in saved["features"]] != [row.id for row in rows]:
        raise ValueError(f"{model}: the features do not cover the training rows in order")
    vectors = np.asarray([feature["vector"] for feature in saved["features"]], dtype=np.float64)
    if not np.isfinite(vectors).all():
        raise ValueError(f"{model}: non-finite features")
    return saved["revision"], vectors


def fit_head(vectors: np.ndarray, robust: np.ndarray) -> dict:
    """Standardization and an L2 logistic head (robust = 1), as center, scale, weights and intercept."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if set(robust.tolist()) != {0, 1}:
        raise ValueError("a head needs both classes")
    scaler = StandardScaler()
    standardized = scaler.fit_transform(vectors)
    model = LogisticRegression(C=C, solver="liblinear", tol=1e-4, max_iter=1000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(standardized, robust)
    return {
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def decisions(head: dict, vectors: np.ndarray) -> np.ndarray:
    """True where the head predicts robust: a margin of at least 0, as the archive's ``LinearProbe.predict``."""
    standardized = (vectors - np.asarray(head["center"])) / np.asarray(head["scale"])
    return head["intercept"] + standardized @ np.asarray(head["weights"]) >= 0.0


def fit(features: Path, rows: dict[str, list[Row]]) -> dict:
    """Every checkpoint's head, as the archive's ``probe.json`` payload."""
    probes = []
    for model, model_rows in rows.items():
        revision, vectors = read_features(features, model, model_rows)
        robust = np.asarray([row.robust for row in model_rows], dtype=np.int64)
        probes.append({"model_id": model, "revision": revision, **fit_head(vectors, robust)})
    return {"probes": probes}


def archived_heads(archive: Path) -> dict[str, dict]:
    """The archive's heads by checkpoint, after checking the archive's SHA-256."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"{archive} is not the scored entry's archive")
    with zipfile.ZipFile(archive) as opened:
        payload = json.loads(opened.read("probe.json"))
    return {probe["model_id"]: probe for probe in payload["probes"]}


def difference(first: dict, second: dict) -> float:
    """The largest absolute difference between two heads over center, scale, weights and intercept."""
    if first["revision"] != second["revision"]:
        raise ValueError(f"{first['model_id']}: the heads are for different revisions")
    return max(float(np.max(np.abs(np.asarray(first[name]) - np.asarray(second[name])))) for name in FIELDS)


def compare(refit: dict, archived: dict[str, dict], features: Path, rows: dict[str, list[Row]]) -> dict:
    """Per checkpoint, the largest head difference and whether both heads decide every training row alike."""
    out = {}
    for probe in refit["probes"]:
        model = probe["model_id"]
        _, vectors = read_features(features, model, rows[model])
        same = decisions(probe, vectors) == decisions(archived[model], vectors)
        out[model] = {"max_difference": difference(probe, archived[model]), "same_decisions": bool(same.all())}
    return out


def feature_difference(first: Path, second: Path, rows: dict[str, list[Row]]) -> dict[str, float]:
    """Per checkpoint, the largest absolute difference between two encodings of the training rows."""
    return {
        model: float(np.max(np.abs(read_features(first, model, r)[1] - read_features(second, model, r)[1])))
        for model, r in rows.items()
    }


def encode(archive: Path, out: Path, rows: dict[str, list[Row]]) -> None:
    """Encode every checkpoint's training rows with the archive's encoder; needs CUDA."""
    import torch
    from huggingface_hub import snapshot_download

    archived_heads(archive)
    extracted = out / "archive"
    with zipfile.ZipFile(archive) as opened:
        opened.extractall(extracted)
    sys.path.insert(0, str(extracted))
    from small_track.contract import MODELS
    from small_track.runtime import Encoder

    for model, model_rows in rows.items():
        revision = MODELS[model].revision
        snapshot_download(model, revision=revision)
        encoder = Encoder(model)
        features = []
        for index, row in enumerate(model_rows, 1):
            features.append({"id": row.id, "vector": encoder.encode(row.problem)[0]})
            print(f"{model}: {index}/{len(model_rows)}", flush=True)
        (out / slug(model)).mkdir(parents=True, exist_ok=True)
        payload = {"model_id": model, "revision": revision, "features": features}
        (out / slug(model) / "features.json").write_text(json.dumps(payload) + "\n")
        del encoder
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("encode")
    step.add_argument("archive", type=Path, help="small-track.zip")
    step.add_argument("out", type=Path, help="features directory to write")
    step = commands.add_parser("fit")
    step.add_argument("features", type=Path)
    step.add_argument("out", type=Path, help="probe.json to write")
    step = commands.add_parser("compare")
    step.add_argument("refit", type=Path, help="probe.json written by fit")
    step.add_argument("archive", type=Path, help="small-track.zip")
    step.add_argument("features", type=Path)
    step = commands.add_parser("features")
    step.add_argument("first", type=Path)
    step.add_argument("second", type=Path)
    args = parser.parse_args()
    rows = training_rows(snapshot_rows())
    if args.command == "encode":
        encode(args.archive, args.out, rows)
    elif args.command == "fit":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(fit(args.features, rows), allow_nan=False) + "\n")
    elif args.command == "compare":
        refit = json.loads(args.refit.read_text())
        print(json.dumps(compare(refit, archived_heads(args.archive), args.features, rows), indent=1))
    else:
        print(json.dumps(feature_difference(args.first, args.second, rows), indent=1))


if __name__ == "__main__":
    main()
