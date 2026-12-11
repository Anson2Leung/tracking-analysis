"""Shared helpers for frame sequences: ordered image files, NAME=DIR arguments, release chunks.

Both ``trackan.track.run_tracker`` and ``trackan.track.write_detections`` (and the legacy
``trackan.track.yolox_bytetrack``) read sequences the same way, so the helpers live here and
depend only on ``trackan.data.release`` (for its ``DatasetError``).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from trackan.data.release import DatasetError, has_annotations

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def image_paths(folder: str | Path) -> list[Path]:
    """Return the supported image files in one sequence, in filename order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder}: sequence image directory does not exist")
    paths = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )
    if not paths:
        raise ValueError(f"{folder}: no supported images found")
    return paths


def parse_sequence_arg(value: str) -> tuple[str, Path]:
    """Parse NAME=IMAGE_DIRECTORY and validate the output-safe sequence name."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("sequence must be NAME=IMAGE_DIRECTORY")
    name, folder = value.split("=", 1)
    if not name or Path(name).name != name or name in {".", ".."}:
        raise argparse.ArgumentTypeError(f"invalid sequence name: {name!r}")
    return name, Path(folder)


def _read_manifest(root: Path) -> dict:
    """Read ``manifest.json`` with the checks the release loader makes, without opening images."""
    path = root / "manifest.json"
    if not path.is_file():
        raise DatasetError(f"{root}: no manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("fps") != 30:
        raise DatasetError(f"{path}: expected schema_version 2 and fps 30")
    if not isinstance(manifest.get("chunks"), list):
        raise DatasetError(f"{path}: no chunks list")
    return manifest


def release_chunks(
    roots: Sequence[str | Path],
    split: str,
    limit: int | None = None,
    missing_annotations: str = "skip",
    missing_images: str = "skip",
    chunk_ids: Sequence[str] | None = None,
) -> list[tuple[str, list[Path]]]:
    """Chunk id and ordered frame paths of every chunk in ``split``, read from the manifests.

    ``limit`` keeps only the first N chunks by chunk id (for smoke runs); ``chunk_ids`` keeps
    only those chunks and fails if one of them is not there.
    """
    out: list[tuple[str, list[Path]]] = []
    seen: set[str] = set()
    for root in map(Path, roots):
        for entry in _read_manifest(root)["chunks"]:
            if entry["split"] != split or (
                chunk_ids is not None and entry["chunk_id"] not in chunk_ids
            ):
                continue
            if missing_annotations == "skip" and not has_annotations(root, entry):
                continue  # same chunk set as the scorers, which skip unlabeled chunks
            chunk_id = entry["chunk_id"]
            if chunk_id in seen:
                raise ValueError(f"chunk {chunk_id} appears in more than one release root")
            seen.add(chunk_id)
            folder = root / entry["path"] / "images"
            paths = [folder / f["image"] for f in entry["frames"]]
            if missing_images == "skip":  # the same frames the loader keeps, in the same order
                paths = [p for p in paths if p.is_file()]
                if not paths:
                    continue
            out.append((chunk_id, paths))
    if not out:
        raise ValueError(f"no chunks in split {split!r} of {', '.join(map(str, roots))}")
    if chunk_ids is not None and (gone := sorted(set(chunk_ids) - {name for name, _ in out})):
        raise ValueError(f"chunks not in split {split!r} with labels and images: {', '.join(gone)}")
    return sorted(out)[:limit]
