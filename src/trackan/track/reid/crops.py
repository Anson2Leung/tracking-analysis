"""Cut fish crops, grouped by track identity, for re-ID training.

Only ``train`` splits are read. Chunks of a recording that also appears in ``--exclude-root``'s
validate split are left out, so the evaluation data is never trained on. An identity is one track
of one chunk (identities are not linked across chunks). Some whole recordings are set aside
(``part`` = ``holdout``) to choose checkpoints.

    python -m trackan.track.reid.crops --data-root $SCRATCH/fishtrack23_clean/data \\
      --exclude-root $SCRATCH/fishtrack23_clean/data/shard_4 --out $SCRATCH/reid_crops

Writes ``<out>/<shard>/<chunk>/<track>_<frame>.jpg`` and ``<out>/index.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from trackan.data.release import load_release

FIELDS = ("path", "identity", "shard", "chunk", "recording", "part")


def release_roots(data_root: Path) -> list[Path]:
    """``data_root`` itself if it is a release, else its ``shard_*`` releases."""
    if (data_root / "manifest.json").is_file():
        return [data_root]
    roots = sorted(p for p in data_root.glob("shard_*") if (p / "manifest.json").is_file())
    if not roots:
        raise ValueError(f"no manifest.json in {data_root} or its shard_* folders")
    return roots


def validate_recordings(root: Path) -> set[str]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return {str(c["recording_id"]) for c in manifest["chunks"] if c["split"] == "validate"}


def sample_boxes(chunk, stride: int, max_per_track: int, min_size: float) -> dict[int, list]:
    """``{track id: [(frame, box), ...]}``, boxes at least ``stride`` frames apart.

    Tracks with fewer than two crops are dropped: they give no positive pair.
    """
    tracks = defaultdict(list)
    for frame in chunk.frames:
        for box in frame.boxes:
            if min(box.w, box.h) < min_size:
                continue
            kept = tracks[box.track_id]
            if not kept or frame.number - kept[-1][0].number >= stride:
                kept.append((frame, box))
    out = {}
    for track, kept in tracks.items():
        if len(kept) > max_per_track:  # spread over the whole track
            step = (len(kept) - 1) / max(max_per_track - 1, 1)
            kept = [kept[round(i * step)] for i in range(max_per_track)]
        if len(kept) >= 2:
            out[track] = kept
    return out


def holdout_recordings(counts: dict[str, int], fraction: float, seed: int) -> set[str]:
    """Whole recordings holding about ``fraction`` of the identities, never all of them."""
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    target, held, total = fraction * sum(counts.values()), set(), 0
    for recording in order[:-1]:
        if total >= target:
            break
        held.add(recording)
        total += counts[recording]
    return held


def _cut(job) -> None:
    image_path, crops = job
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        for box, target in crops:
            left, top = int(box.x), int(box.y)
            right = max(int(round(box.x + box.w)), left + 1)
            bottom = max(int(round(box.y + box.h)), top + 1)
            image.crop((left, top, right, bottom)).save(target, quality=95)


def build(
    roots: Sequence[Path],
    out: Path,
    excluded: set[str],
    stride: int = 10,
    max_per_track: int = 16,
    min_size: float = 16.0,
    holdout: float = 0.1,
    seed: int = 0,
    workers: int = 8,
) -> dict:
    """Write the crops and ``index.csv`` to ``out`` and return the counts."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rows, images = [], defaultdict(list)
    identities: dict[str, set[str]] = defaultdict(set)
    left_out = 0
    for root in roots:
        shard = root.name
        chunks = load_release(
            root, split="train", check=False, missing_annotations="skip", missing_images="skip"
        )
        print(f"{shard}: {len(chunks)} train chunks", flush=True)
        for chunk in chunks:
            recording = str(chunk.recording_id)
            if recording in excluded:
                left_out += 1
                continue
            folder = out / shard / chunk.chunk_id
            for track, kept in sample_boxes(chunk, stride, max_per_track, min_size).items():
                folder.mkdir(parents=True, exist_ok=True)
                identity = f"{shard}/{chunk.chunk_id}/{track}"
                identities[recording].add(identity)
                for frame, box in kept:
                    target = folder / f"{track}_{frame.number:05d}.jpg"
                    images[frame.image].append((box, target))
                    rows.append(
                        {
                            "path": target.relative_to(out).as_posix(),
                            "identity": identity,
                            "shard": shard,
                            "chunk": f"{shard}/{chunk.chunk_id}",
                            "recording": recording,
                        }
                    )
    if len(identities) < 2:
        raise ValueError("need identities from at least two recordings")
    held = holdout_recordings({r: len(v) for r, v in identities.items()}, holdout, seed)
    for row in rows:
        row["part"] = "holdout" if row["recording"] in held else "train"
    print(f"cutting {len(rows)} crops from {len(images)} images", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(_cut, images.items()))
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "crops": len(rows),
        "identities": sum(map(len, identities.values())),
        "recordings": len(identities),
        "holdout_recordings": len(held),
        "chunks_left_out_as_validate_recordings": left_out,
        "stride": stride,
        "max_per_track": max_per_track,
        "min_size": min_size,
        "seed": seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument(
        "--exclude-root",
        required=True,
        type=Path,
        help="release whose validate recordings are never used",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=10, help="frames between crops of a fish")
    parser.add_argument("--max-per-track", type=int, default=16)
    parser.add_argument("--min-size", type=float, default=16.0, help="shortest box side in pixels")
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    summary = build(
        release_roots(args.data_root),
        args.out,
        validate_recordings(args.exclude_root),
        args.stride,
        args.max_per_track,
        args.min_size,
        args.holdout,
        args.seed,
        args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
