"""Draw one chunk side by side: ground truth (left) and a detector + tracker's tracks (right).

Every box is outlined in a colour picked from its track id and labelled with the id (the right
panel also shows the confidence), so identity switches and missed or extra fish are easy to spot.
It reads what an evaluation run already wrote, ``RUN_DIR/<detector>/tracks/<tracker>/<chunk>.txt``,
and the chunk's frames and ground truth from the release. No GPU is needed.

    python -m trackan.track.visualize RUN_DIR --release-root ROOT --split validate \\
      --detector rfdetr --tracker boxmot:bytetrack --list
    python -m trackan.track.visualize RUN_DIR --release-root ROOT --split validate \\
      --detector rfdetr --tracker boxmot:bytetrack --chunk 0101

Writes ``frame_0001.png`` ... and ``<chunk>.mp4`` (when OpenCV is installed) to
``RUN_DIR/viz/<detector>_<tracker>_<chunk>/`` unless ``--out`` says otherwise. Ground-truth ids are
the release's track ids; predicted ids are the tracker's own, so the two sides are not expected to
use the same numbers: what matters is whether one fish keeps one id.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from trackan.data.mot import read_rows
from trackan.data.release import SPLITS, add_missing_annotations_argument, load_release

# Distinct, colour-blind-friendly-ish outline colours; an id always gets the same one.
PALETTE = [
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (255, 255, 255),
    (148, 103, 189),
    (140, 86, 75),
    (127, 255, 0),
    (255, 105, 180),
]
TEXT_DARK = (20, 20, 20)
STRIP = (19, 41, 61)
STRIP_TEXT = (238, 244, 245)


def tracker_folder(tracker: str) -> str:
    """Folder name of a tracker spec: ``boxmot:bytetrack`` -> ``boxmot_bytetrack``."""
    return re.sub(r"[^A-Za-z0-9]", "_", tracker)


def parse_frames(spec: str | None, count: int) -> list[int]:
    """All frames for ``None``; ``"5-20"`` or ``"7"`` -> that range, clipped to 1..count."""
    if not spec:
        return list(range(1, count + 1))
    first, _, last = spec.partition("-")
    lo, hi = int(first), int(last or first)
    if lo < 1 or hi < lo:
        raise ValueError(f"--frames must look like 5-20 or 7, got {spec!r}")
    return list(range(lo, min(hi, count) + 1))


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def _color(track_id: int) -> tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def draw_panel(image: Image.Image, boxes, title: str, show_conf: bool) -> Image.Image:
    """Copy of ``image`` with a title strip and labelled boxes ``(id, x, y, w, h, conf)``."""
    w, h = image.size
    scale = max(1.0, min(w, h) / 540)
    line = max(2, round(2 * scale))
    font = _font(round(18 * scale))
    strip_h = round(36 * scale)
    panel = Image.new("RGB", (w, h + strip_h), STRIP)
    panel.paste(image.convert("RGB"), (0, strip_h))
    draw = ImageDraw.Draw(panel)
    # Shrink the title until it fits a narrow image (down to a 9 px font).
    size = round(20 * scale)
    title_font = _font(size)
    while size > 9 and draw.textlength(title, font=title_font) > w - 2 * round(10 * scale):
        size -= 1
        title_font = _font(size)
    draw.text((round(10 * scale), round(8 * scale)), title, fill=STRIP_TEXT, font=title_font)
    for track_id, x, y, bw, bh, conf in boxes:
        color = _color(int(track_id))
        top = y + strip_h
        draw.rectangle([x, top, x + bw, top + bh], outline=color, width=line)
        label = f"{int(track_id)}" + (f" {conf:.2f}" if show_conf else "")
        left, upper, right, lower = draw.textbbox((0, 0), label, font=font)
        pad = round(3 * scale)
        lx, ly = x, max(strip_h, top - (lower - upper) - 2 * pad)
        draw.rectangle(
            [lx, ly, lx + (right - left) + 2 * pad, ly + (lower - upper) + 2 * pad], fill=color
        )
        draw.text((lx + pad - left, ly + pad - upper), label, fill=TEXT_DARK, font=font)
    return panel


def side_by_side(left: Image.Image, right: Image.Image, max_width: int | None) -> Image.Image:
    """Join two panels horizontally with a thin gap, then shrink to ``max_width`` if wider."""
    gap = 8
    out = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), STRIP)
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    if max_width and out.width > max_width:
        out = out.resize((max_width, round(out.height * max_width / out.width)), Image.LANCZOS)
    return out


def write_video(frames: list[Path], path: Path, fps: float) -> bool:
    """MP4 from PNG frames with OpenCV; ``False`` (and nothing written) without OpenCV."""
    try:
        import cv2
    except ImportError:
        return False
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for frame in frames:
            img = cv2.imread(str(frame))
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            writer.write(img)
    finally:
        writer.release()
    return True


def list_chunks(tracks_dir: Path, args) -> None:
    """Print the chunks that have a track file, with frame and ground-truth box counts."""
    ids = sorted(p.stem for p in tracks_dir.glob("*.txt"))
    chunks = {
        c.chunk_id: c
        for c in load_release(
            args.release_root,
            split=args.split,
            check=False,
            missing_annotations=args.missing_annotations,
            missing_images=args.missing_images,
            chunk_ids=ids,
        )
    }
    print(f"{len(ids)} chunks with tracks in {tracks_dir}")
    print("chunk     frames  gt_boxes  pred_boxes")
    for cid in ids:
        chunk = chunks.get(cid)
        pred = sum(len(v) for v in read_rows(tracks_dir / f"{cid}.txt").values())
        if chunk is None:
            print(f"{cid:<9} {'?':>6}  {'?':>8}  {pred:>10}  (not in this release/split)")
            continue
        gt = sum(len(f.boxes) for f in chunk.frames)
        print(f"{cid:<9} {chunk.frame_count:>6}  {gt:>8}  {pred:>10}")


def run(args) -> Path:
    """Draw the chunk and return the output folder."""
    detector_dir = args.run_dir / args.detector
    tracks_root = detector_dir / "tracks"
    if not tracks_root.is_dir():
        found = sorted(p.name for p in args.run_dir.glob("*/tracks"))
        raise ValueError(f"no tracks in {tracks_root}; detectors with tracks: {found or 'none'}")
    folder = tracker_folder(args.tracker)
    tracks_dir = tracks_root / folder
    if not tracks_dir.is_dir():
        found = sorted(p.name for p in tracks_root.iterdir() if p.is_dir())
        raise ValueError(f"no tracker folder {tracks_dir}; available: {', '.join(found) or 'none'}")
    if args.list:
        list_chunks(tracks_dir, args)
        return tracks_dir
    if not args.chunk:
        raise ValueError("give --chunk ID (use --list to see the chunk ids)")
    track_file = tracks_dir / f"{args.chunk}.txt"
    if not track_file.is_file():
        raise ValueError(f"no track file {track_file}; run with --list to see the chunk ids")
    chunks = load_release(
        args.release_root,
        split=args.split,
        check=False,
        missing_annotations=args.missing_annotations,
        missing_images=args.missing_images,
        chunk_ids=[args.chunk],
    )
    if not chunks:
        raise ValueError(
            f"chunk {args.chunk} is not in split {args.split!r} of {args.release_root}"
        )
    chunk = chunks[0]
    predicted = read_rows(track_file)
    out = args.out or args.run_dir / "viz" / f"{args.detector}_{folder}_{args.chunk}"
    out.mkdir(parents=True, exist_ok=True)
    numbers = parse_frames(args.frames, chunk.frame_count)
    written = []
    for n in numbers:
        frame = chunk.frames[n - 1]
        gt = [(b.track_id, b.x, b.y, b.w, b.h, 1.0) for b in frame.boxes]
        pred = predicted.get(n, [])
        with Image.open(frame.image) as image:
            image.load()
            head = f"chunk {chunk.chunk_id} · frame {n}/{chunk.frame_count}"
            left = draw_panel(image, gt, f"Ground truth · {head} · {len(gt)} fish", False)
            right = draw_panel(
                image, pred, f"{args.detector} + {args.tracker} · {len(pred)} boxes", True
            )
        path = out / f"frame_{n:04d}.png"
        side_by_side(left, right, args.max_width).save(path)
        written.append(path)
    print(f"wrote {len(written)} frames to {out}")
    if written and not args.no_video:
        video = out / f"{args.chunk}.mp4"
        if write_video(written, video, args.fps):
            print(f"wrote {video}")
        else:
            print("OpenCV not installed: PNG frames only (install opencv-python for the MP4)")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help="evaluation output folder (OUT_DIR of the run)")
    parser.add_argument("--release-root", type=Path, required=True, help="release the run used")
    parser.add_argument("--split", choices=SPLITS, default="validate", help="default: validate")
    parser.add_argument("--detector", required=True, help="detector folder, e.g. rfdetr or yolox")
    parser.add_argument(
        "--tracker",
        required=True,
        help="tracker as in TRACKERS or its folder: boxmot:bytetrack, iou",
    )
    parser.add_argument("--chunk", help="chunk id to draw (see --list)")
    parser.add_argument("--list", action="store_true", help="list chunk ids with tracks and exit")
    parser.add_argument(
        "--out", type=Path, help="default: RUN_DIR/viz/<detector>_<tracker>_<chunk>"
    )
    parser.add_argument("--frames", help="frame range to draw, e.g. 1-50 (default: all)")
    parser.add_argument(
        "--max-width", type=int, default=1920, help="shrink wider images to this (0 = keep size)"
    )
    parser.add_argument("--fps", type=float, default=10, help="MP4 frame rate (default 10)")
    parser.add_argument("--no-video", action="store_true", help="PNG frames only")
    add_missing_annotations_argument(parser)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
