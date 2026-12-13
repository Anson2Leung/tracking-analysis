"""Run a detector over frame sequences and write detections as MOT det files.

This is the detect-only stage: no tracker is imported, so it runs in whichever environment
the model needs (for YOLOX, the training environment). Output is one file per sequence,
``<out>/<sequence>.txt`` with rows ``frame,-1,left,top,width,height,conf``, which
``python -m trackan.track.run_tracker`` reads to run any tracker, and which can be scored
with ``python -m trackan.score.track`` after tracking.

Sequences are the chunks of ``--release-root`` (named by chunk id, so output scores directly
against the same release) or ``--sequence NAME=IMAGE_DIR`` (frames sorted by filename).

``--detector`` is ``yolox`` (default), ``rfdetr`` or ``package.module:factory`` for any other
model; see ``trackan.track.detector_backends``. Extra factory arguments go in ``--param key=value``.

    PYTHONPATH=/home/ansonl32/YOLOX python -m trackan.track.write_detections \\
      --release-root data/shard_4 --split validate --out runs/dets \\
      --exp-file exp.py --checkpoint best_ckpt.pth --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from trackan.data.mot import write_detections
from trackan.data.release import SPLITS, add_missing_annotations_argument
from trackan.track.detector_backends import build_detector, parse_value
from trackan.track.sequences import image_paths, parse_sequence_arg, release_chunks

TIMING_FILE = "_timing.json"  # not a sequence file; those are <chunk>.txt


def read_image(path: Path) -> np.ndarray:
    """Read an image as a BGR uint8 array."""
    try:
        import cv2
    except ImportError:
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return image


def detect_sequence(
    detector,
    paths: Sequence[Path],
    reader: Callable[[Path], np.ndarray] = read_image,
) -> list[tuple[int, float, float, float, float, float]]:
    """Detect every frame (numbered from 1) and return ``(frame, x, y, w, h, conf)`` rows."""
    if getattr(detector, "wants_paths", False):  # reads the files itself, in batches
        step = max(1, int(getattr(detector, "batch", 1)))
        per_frame = []
        for start in range(0, len(paths), step):
            per_frame += detector.detect_paths(list(paths[start : start + step]))
    else:
        per_frame = [detector.detect(reader(path)) for path in paths]
    rows = []
    for frame, boxes in enumerate(per_frame, start=1):
        boxes = np.asarray(boxes, dtype=float).reshape((-1, 5))
        rows += [
            (frame, x1, y1, x2 - x1, y2 - y1, score) for x1, y1, x2, y2, score in boxes.tolist()
        ]
    return rows


def run(
    detector,
    sequences: Sequence[tuple[str, Sequence[Path]]],
    out_dir: str | Path,
    overwrite: bool = False,
    skip_existing: bool = False,
    log: Callable[[str], None] = print,
    info: dict | None = None,
) -> list[Path]:
    """Detect every sequence and write one det file each; return the files written.

    Also records detection speed in ``<out>/_timing.json`` (frames, seconds, fps, plus ``info``);
    a resumed run (``skip_existing``) adds to the totals already there.
    """
    out_dir = Path(out_dir)
    names = [name for name, _ in sequences]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate sequence name: {next(n for n in names if names.count(n) > 1)}")
    if any(not n or Path(n).name != n or n in {".", ".."} for n in names):
        raise ValueError("sequence names must be simple file names")
    existing = [n for n in names if (out_dir / f"{n}.txt").exists()]
    if existing and not (overwrite or skip_existing):
        raise FileExistsError(
            f"{out_dir / (existing[0] + '.txt')} already exists; pass --overwrite to replace "
            "it or --skip-existing to keep finished sequences"
        )
    written, started, last_log = [], time.monotonic(), 0.0
    frames_done, seconds_detecting = 0, 0.0
    for index, (name, paths) in enumerate(sequences, start=1):
        target = out_dir / f"{name}.txt"
        if skip_existing and target.exists() and not overwrite:
            continue
        began = time.monotonic()
        rows = detect_sequence(detector, paths)
        seconds_detecting += time.monotonic() - began
        frames_done += len(paths)
        written.append(write_detections(target, rows))
        now = time.monotonic()
        if now - last_log >= 10 or index == len(sequences):
            last_log = now
            log(
                f"[{index}/{len(sequences)}] {name}: {len(paths)} frames, {len(rows)} boxes "
                f"[{now - started:.0f}s]"
            )
    if frames_done:
        write_timing(out_dir, frames_done, seconds_detecting, info or {}, add=skip_existing)
    return written


def write_timing(out_dir: Path, frames: int, seconds: float, info: dict, add: bool = False) -> Path:
    """Write ``_timing.json``; with ``add`` the totals are added to an existing file."""
    path = Path(out_dir) / TIMING_FILE
    if add and path.is_file():
        try:
            before = json.loads(path.read_text(encoding="utf-8"))
            frames += int(before.get("frames", 0))
            seconds += float(before.get("seconds", 0.0))
        except (ValueError, OSError):
            pass  # unreadable timing file: start over
    record = {
        **info,
        "frames": frames,
        "seconds": round(seconds, 3),
        "fps": round(frames / seconds, 3) if seconds > 0 else None,
    }
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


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
    parser.add_argument("--out", required=True, type=Path, help="directory for det files")
    add_missing_annotations_argument(parser)
    parser.add_argument(
        "--chunks",
        nargs="+",
        metavar="ID",
        help="only these chunks (default: every chunk of the split)",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        help="only the first N chunks by id (smoke runs; give the same N to run_tracker and score)",
    )
    parser.add_argument(
        "--detector",
        default="yolox",
        help="yolox, rfdetr, rfdetr_team, yolo26 or package.module:factory",
    )
    parser.add_argument("--exp-file", help="yolox: experiment file")
    parser.add_argument("--checkpoint", help="yolox, rfdetr or yolo26: trained checkpoint")
    parser.add_argument("--device", help="torch device, for example cuda:0")
    parser.add_argument(
        "--conf", type=float, help="confidence floor (yolox default: exp; rfdetr default: 0.05)"
    )
    parser.add_argument("--nms", type=float, help="yolox: NMS threshold (default: exp)")
    parser.add_argument("--test-size", type=int, help="yolox: square input size (default: exp)")
    parser.add_argument("--fp16", action="store_true", default=None, help="yolox: half precision")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra argument for a custom detector factory; repeatable",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing det files")
    parser.add_argument(
        "--skip-existing", action="store_true", help="keep existing det files (resume a run)"
    )
    args = parser.parse_args(argv)

    if bool(args.release_root) == bool(args.sequence):
        parser.error("give exactly one of --release-root and --sequence")
    params: dict[str, object] = {}
    for item in args.param:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--param must be KEY=VALUE, got {item!r}")
        params[key] = parse_value(value)
    for key in ("exp_file", "checkpoint", "device", "conf", "nms", "test_size", "fp16"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    if args.detector == "yolox" and not (params.get("exp_file") and params.get("checkpoint")):
        parser.error("the yolox detector needs --exp-file and --checkpoint")
    if args.detector in ("rfdetr", "rfdetr_team", "yolo26") and not params.get("checkpoint"):
        parser.error(f"the {args.detector} detector needs --checkpoint")

    try:
        sequences = (
            release_chunks(
                args.release_root,
                args.split,
                args.max_sequences,
                args.missing_annotations,
                args.missing_images,
                args.chunks,
            )
            if args.release_root
            else [(name, image_paths(folder)) for name, folder in args.sequence]
        )
        detector = build_detector(args.detector, **params)
        written = run(
            detector,
            sequences,
            args.out,
            args.overwrite,
            args.skip_existing,
            info={"detector": args.detector, "device": params.get("device") or "default"},
        )
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
    print(f"wrote {len(written)} det file(s) to {args.out}")


if __name__ == "__main__":
    main()
