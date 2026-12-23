"""Write tracking results as CDC submission files: one JSON file per chunk.

Each record follows the annotation format of CDC 2026 Document 02 (Data Technical
Specifications): ``image``, ``class_id`` (0 = fish), ``track_id``, ``bbox`` (top-left ``x``, ``y``,
``width``, ``height`` in pixels) and ``center``. The file is a flat list of records, like the
release's ``annotations.json``, with ``bbox`` in whole pixels and no confidence. Track ids
are made unique across chunks (``chunk id * 100000 + n``), since Document 02 never reuses one in
another chunk.

    uv run python -m trackan.track.write_submission --release-root ROOT --split test \\
      --tracks runs/tracks/iou --out runs/submission
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from trackan.data.mot import read_rows
from trackan.data.release import SPLITS, Chunk, load_release
from trackan.track.run_tracker import clip_rows

IDS_PER_CHUNK = 100_000


def chunk_records(chunk: Chunk, track_file: Path) -> list[dict]:
    """Submission records for one chunk from its MOT track file, boxes clipped to the image."""
    if not chunk.chunk_id.isdigit():
        raise ValueError(f"chunk id {chunk.chunk_id!r} is not a number; cannot build track ids")
    rows = [
        (frame, track_id, x, y, w, h, conf)
        for frame, items in read_rows(track_file).items()
        for track_id, x, y, w, h, conf in items
    ]
    outside = sorted({r[0] for r in rows if not 1 <= r[0] <= chunk.frame_count})
    if outside:
        raise ValueError(f"{track_file}: frames {outside[:5]} outside 1..{chunk.frame_count}")
    rows = clip_rows(rows, [(f.height, f.width) for f in chunk.frames])
    rows.sort(key=lambda r: (r[0], r[1]))
    ids = {old: n for n, old in enumerate(sorted({r[1] for r in rows}), 1)}
    if len(ids) >= IDS_PER_CHUNK:
        raise ValueError(f"{track_file}: more than {IDS_PER_CHUNK - 1} track ids")
    records, seen = [], set()
    for frame, old_id, x, y, w, h, _ in rows:
        if (frame, old_id) in seen:
            raise ValueError(f"{track_file}: track id {old_id} repeats in frame {frame}")
        seen.add((frame, old_id))
        # whole pixels: round the corners, not the size, so a box cannot grow past the image edge
        left, top = round(x), round(y)
        width, height = round(x + w) - left, round(y + h) - top
        if width <= 0 or height <= 0:
            continue
        records.append(
            {
                "image": chunk.frames[frame - 1].image.name,
                "class_id": 0,
                "track_id": int(chunk.chunk_id) * IDS_PER_CHUNK + ids[old_id],
                "bbox": {"x": left, "y": top, "width": width, "height": height},
                "center": {"x": left + width / 2, "y": top + height / 2},
            }
        )
    return records


def write_submission(chunks: Sequence[Chunk], tracks_dir: Path, out_dir: Path) -> list[Path]:
    """Write ``out_dir/<chunk id>.json`` for every chunk; every chunk needs a track file."""
    missing = [c.chunk_id for c in chunks if not (tracks_dir / f"{c.chunk_id}.txt").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} chunks have no track file, e.g. {missing[:5]}")
    # build everything first, so a bad file leaves no half-written submission
    built = [(c.chunk_id, chunk_records(c, tracks_dir / f"{c.chunk_id}.txt")) for c in chunks]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for chunk_id, records in built:
        path = out_dir / f"{chunk_id}.json"
        path.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--tracks", required=True, type=Path, help="directory of track files")
    parser.add_argument("--out", required=True, type=Path, help="directory for the JSON files")
    parser.add_argument(
        "--missing-images",
        choices=("error", "skip"),
        default="skip",
        help="manifest frames without an image file; use the same setting as for tracking",
    )
    args = parser.parse_args(argv)
    try:
        # a test split has no annotations, so they are never required here
        chunks = load_release(
            args.release_root,
            args.split,
            check=False,
            missing_annotations="empty",
            missing_images=args.missing_images,
        )
        if not chunks:
            raise ValueError(f"no chunks in split {args.split!r}")
        written = write_submission(chunks, args.tracks, args.out)
    except (ValueError, OSError) as exc:
        sys.exit(f"error: {exc}")
    print(f"wrote {len(written)} submission file(s) to {args.out}")


if __name__ == "__main__":
    main()
