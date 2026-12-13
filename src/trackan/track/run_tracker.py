"""Track from detections: turn per-frame boxes into track IDs, with any tracker.

This starts *after* detection. It needs, per sequence, the ordered frames (for their
size, and for trackers that want pixels) and the boxes for each frame. It does not run
a detector. Boxes come from one of:

* ``--detections DIR``: one MOT det file per sequence, ``DIR/<sequence>.txt`` with
  ``frame,-1,left,top,width,height,conf`` (what ``trackan-yolox-bytetrack --save-detections``
  writes).
* ``--from-release``: the release's ground-truth boxes with confidence 1.0, giving an
  oracle upper bound for a tracker.

Sequences are either the chunks of ``--release-root`` (names are chunk ids, so the
output scores directly against the same release) or ``--sequence NAME=IMAGE_DIR``.

``--tracker`` is ``bytetrack``, ``iou``, ``boxmot:<name>`` (for example ``boxmot:ocsort``) or
``package.module:factory`` (see
``trackan.track.trackers``); ``passthrough`` skips tracking and writes the identities already
present in the det files, for tracks produced elsewhere. Output is one MOT track file per
sequence, ready for ``python -m trackan.score.track``. Tracker boxes are clipped to the image
(``passthrough`` writes them unchanged).

    uv run python -m trackan.track.run_tracker --release-root data/shard_4 \\
      --detections runs/dets --tracker iou --out runs/tracks/iou
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from trackan.data.mot import read_rows, write_tracker
from trackan.data.release import SPLITS, add_missing_annotations_argument, load_release
from trackan.track.detector_backends import parse_value
from trackan.track.sequences import image_paths, parse_sequence_arg
from trackan.track.trackers import track_sequence, tracker_factory

PASSTHROUGH = "passthrough"


@dataclass
class SequenceInput:
    """One sequence: ordered frames, their sizes and the boxes to track."""

    name: str
    paths: list[Path]
    sizes: list[tuple[int, int]]  # (height, width) per frame
    boxes: list[np.ndarray]  # (N, 5) x1, y1, x2, y2, score per frame


def _xyxy(rows) -> np.ndarray:
    """(id, x, y, w, h, conf) rows -> (N, 5) x1, y1, x2, y2, conf."""
    return np.asarray([(x, y, x + w, y + h, c) for _, x, y, w, h, c in rows], dtype=float).reshape(
        (-1, 5)
    )


def _frame_boxes(detections: dict, count: int, name: str) -> list[np.ndarray]:
    """Per-frame detections for frames 1..count; frames without detections are empty."""
    extra = sorted(f for f in detections if not 1 <= f <= count)
    if extra:
        raise ValueError(f"{name}: detections reference frames {extra[:5]} outside 1..{count}")
    return [_xyxy(detections.get(f, [])) for f in range(1, count + 1)]


def release_inputs(
    roots: Sequence[str | Path],
    split: str,
    detections_dir: Path | None,
    from_release: bool,
    limit: int | None = None,
    missing_annotations: str = "skip",
    missing_images: str = "skip",
    chunk_ids: Sequence[str] | None = None,
) -> list[SequenceInput]:
    """Sequences from the chunks of release roots, named by chunk id."""
    chunks = sorted(
        load_release(
            list(roots),
            split=split,
            check=False,
            missing_annotations=missing_annotations,
            missing_images=missing_images,
            limit=limit,
            chunk_ids=chunk_ids,
        ),
        key=lambda c: c.chunk_id,
    )
    chunks = chunks[:limit]
    if not chunks:
        raise ValueError(f"no chunks in split {split!r} of {', '.join(map(str, roots))}")
    out = []
    for chunk in chunks:
        if from_release:
            boxes = [
                np.asarray(
                    [(b.x, b.y, b.x + b.w, b.y + b.h, 1.0) for b in frame.boxes], dtype=float
                ).reshape((-1, 5))
                for frame in chunk.frames
            ]
        else:
            assert detections_dir is not None
            det_path = detections_dir / f"{chunk.chunk_id}.txt"
            if not det_path.is_file():
                raise ValueError(f"missing detections for sequence {chunk.chunk_id}: {det_path}")
            boxes = _frame_boxes(read_rows(det_path), chunk.frame_count, chunk.chunk_id)
        out.append(
            SequenceInput(
                chunk.chunk_id,
                [f.image for f in chunk.frames],
                [(f.height, f.width) for f in chunk.frames],
                boxes,
            )
        )
    return out


def image_inputs(
    named_dirs: Sequence[tuple[str, Path]], detections_dir: Path
) -> list[SequenceInput]:
    """Sequences from ``NAME=IMAGE_DIR`` pairs, detections in ``detections_dir/NAME.txt``."""
    out = []
    for name, folder in named_dirs:
        paths = image_paths(folder)
        det_path = detections_dir / f"{name}.txt"
        if not det_path.is_file():
            raise ValueError(f"missing detections for sequence {name}: {det_path}")
        sizes = []
        for path in paths:
            with Image.open(path) as image:
                sizes.append((image.height, image.width))
        out.append(
            SequenceInput(name, paths, sizes, _frame_boxes(read_rows(det_path), len(paths), name))
        )
    return out


def clip_rows(rows: Sequence[tuple], sizes: Sequence[tuple[int, int]]) -> list[tuple]:
    """Clip (frame, id, left, top, width, height, conf) rows to their frame's image.

    Motion-model trackers predict boxes that can reach past the image edge, which CDC Document 04
    counts as invalid. ``sizes`` holds ``(height, width)`` for frames 1..N; a box left with no
    area inside the image is dropped.
    """
    out = []
    for frame, track_id, x, y, w, h, conf in rows:
        height, width = sizes[frame - 1]
        if x < 0 or y < 0 or x + w > width or y + h > height:
            right, bottom = min(x + w, width), min(y + h, height)
            x, y = max(x, 0), max(y, 0)
            w, h = right - x, bottom - y
        if w > 0 and h > 0:
            out.append((frame, track_id, x, y, w, h, conf))
    return out


def track_inputs(
    sequences: Sequence[SequenceInput],
    out_dir: str | Path,
    make_tracker: Callable[[], object],
    overwrite: bool = False,
) -> list[Path]:
    """Track every sequence with a fresh tracker and write one MOT file per sequence."""
    out_dir = Path(out_dir)
    names = [s.name for s in sequences]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate sequence name: {next(n for n in names if names.count(n) > 1)}")
    targets = [out_dir / f"{name}.txt" for name in names]
    existing = [t for t in targets if t.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{existing[0]} already exists; pass --overwrite to replace it")
    written = []
    for seq in sequences:
        by_path = {
            path: (boxes, size)
            for path, boxes, size in zip(seq.paths, seq.boxes, seq.sizes, strict=True)
        }
        if len(by_path) != len(seq.paths):
            raise ValueError(f"{seq.name}: duplicate frame paths")

        def predict(path, by_path=by_path):
            boxes, (height, width) = by_path[path]
            return boxes, {"height": height, "width": width}

        height, width = seq.sizes[0]
        # Boxes are in original pixels, so the model size equals the image size.
        rows = track_sequence(seq.paths, predict, make_tracker(), (height, width))
        written.append(write_tracker(out_dir / f"{seq.name}.txt", clip_rows(rows, seq.sizes)))
    return written


def passthrough(
    detections_dir: str | Path, out_dir: str | Path, names: Sequence[str], overwrite: bool = False
) -> list[Path]:
    """Copy identities from det files with ids >= 0 into track files, unchanged."""
    out_dir, written = Path(out_dir), []
    for name in names:
        source = Path(detections_dir) / f"{name}.txt"
        target = out_dir / f"{name}.txt"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists; pass --overwrite to replace it")
        rows = []
        for frame, items in read_rows(source).items():
            for track_id, x, y, w, h, conf in items:
                if track_id < 0:
                    raise ValueError(f"{source}: frame {frame} has no track id for passthrough")
                rows.append((frame, track_id, x, y, w, h, conf))
        written.append(write_tracker(target, rows))
    return written


def truth_tracks(
    roots: Sequence[str | Path],
    split: str,
    out_dir: str | Path,
    overwrite: bool = False,
    limit: int | None = None,
    missing_annotations: str = "skip",
    missing_images: str = "skip",
) -> list[Path]:
    """Write the release's own ground-truth identities as track files (a perfect tracker).

    Scoring these must give exactly 1.0, whatever the frame spacing, so it checks the loader,
    frame numbering and ground-truth conversion without involving any tracker.
    """
    chunks = load_release(
        list(roots),
        split=split,
        check=False,
        missing_annotations=missing_annotations,
        missing_images=missing_images,
        limit=limit,
    )
    out_dir, written = Path(out_dir), []
    for chunk in chunks:
        target = out_dir / f"{chunk.chunk_id}.txt"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists; pass --overwrite to replace it")
        rows = [
            (frame.number, box.track_id, box.x, box.y, box.w, box.h, 1.0)
            for frame in chunk.frames
            for box in frame.boxes
        ]
        written.append(write_tracker(target, rows))
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release-root", nargs="+", help="release root(s); sequences are chunks")
    parser.add_argument("--split", default="validate", choices=SPLITS)
    parser.add_argument(
        "--sequence",
        action="append",
        type=parse_sequence_arg,
        metavar="NAME=IMAGE_DIRECTORY",
        help="ordered frame directory (instead of --release-root); repeatable",
    )
    parser.add_argument("--detections", type=Path, help="directory of <sequence>.txt det files")
    parser.add_argument(
        "--from-release",
        action="store_true",
        help="use the release's ground-truth boxes as detections (oracle)",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack",
        help=f"bytetrack, iou, package.module:factory or {PASSTHROUGH} (default: bytetrack)",
    )
    parser.add_argument("--out", required=True, type=Path, help="directory for track files")
    parser.add_argument("--max-sequences", type=int, help="only the first N chunks by id")
    parser.add_argument(
        "--chunks",
        nargs="+",
        metavar="ID",
        help="only these chunks (default: every chunk of the split)",
    )
    add_missing_annotations_argument(parser)
    parser.add_argument("--overwrite", action="store_true", help="replace existing track files")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--track-thresh", type=float, default=0.5, help="bytetrack")
    parser.add_argument("--track-buffer", type=int, default=30, help="bytetrack")
    parser.add_argument("--match-thresh", type=float, default=0.8, help="bytetrack")
    parser.add_argument("--iou-thresh", type=float, default=0.3, help="iou tracker")
    parser.add_argument("--max-age", type=int, default=30, help="iou tracker")
    parser.add_argument("--min-score", type=float, default=0.0, help="iou tracker")
    parser.add_argument(
        "--tracker-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="setting for the chosen tracker (its own option names); repeatable",
    )
    args = parser.parse_args(argv)

    if bool(args.release_root) == bool(args.sequence):
        parser.error("give exactly one of --release-root and --sequence")
    if args.from_release == bool(args.detections):
        parser.error("give exactly one of --detections and --from-release")
    if args.from_release and not args.release_root:
        parser.error("--from-release needs --release-root")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    options: dict[str, object] = {}
    for item in args.tracker_param:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--tracker-param must be KEY=VALUE, got {item!r}")
        options[key] = parse_value(value)

    try:
        if args.tracker == PASSTHROUGH and args.from_release:
            written = truth_tracks(
                args.release_root,
                args.split,
                args.out,
                args.overwrite,
                args.max_sequences,
                args.missing_annotations,
                args.missing_images,
            )
        elif args.tracker == PASSTHROUGH:
            if not args.detections:
                parser.error("passthrough needs --detections with track ids")
            names = (
                [
                    c.chunk_id
                    for c in load_release(
                        args.release_root,
                        args.split,
                        check=False,
                        missing_annotations=args.missing_annotations,
                        missing_images=args.missing_images,
                        limit=args.max_sequences,
                        chunk_ids=args.chunks,
                    )
                ]
                if args.release_root
                else [name for name, _ in args.sequence]
            )
            written = passthrough(args.detections, args.out, names, args.overwrite)
        else:
            sequences = (
                release_inputs(
                    args.release_root,
                    args.split,
                    args.detections,
                    args.from_release,
                    args.max_sequences,
                    args.missing_annotations,
                    args.missing_images,
                    args.chunks,
                )
                if args.release_root
                else image_inputs(args.sequence, args.detections)
            )
            factory = tracker_factory(
                args.tracker,
                fps=args.fps,
                track_thresh=args.track_thresh,
                track_buffer=args.track_buffer,
                match_thresh=args.match_thresh,
                iou_thresh=args.iou_thresh,
                max_age=args.max_age,
                min_score=args.min_score,
                options=options,
            )
            print(f"tracker {args.tracker}, options {options or '(defaults)'}", flush=True)
            written = track_inputs(sequences, args.out, factory, args.overwrite)
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
    print(f"wrote {len(written)} track file(s) to {args.out}")


if __name__ == "__main__":
    main()
