"""Loader for the official competition release: manifest.json plus per-chunk annotations.json."""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

SPLITS = (
    "train",
    "validate",
    "test",
    "extra",
)  # "extra": the labeled detection/tracking supplement
# What to do with a chunk that has no annotations.json: fail, leave it out, or read it as "no fish".
MISSING_ANNOTATIONS = ("error", "skip", "empty")
# What to do with a manifest frame whose image file is not on disk: fail, or drop the frame.
MISSING_IMAGES = ("error", "skip")
CENTER_TOL = 1e-3


class DatasetError(ValueError):
    """Raised when a release does not match the documented format."""


@dataclass
class Box:
    """One fish box in pixels, top-left corner plus size."""

    track_id: int
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        """Box center x."""
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        """Box center y."""
        return self.y + self.h / 2


@dataclass
class Frame:
    """One image of a chunk with its size and boxes."""

    number: int
    image: Path
    source_number: int
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)


@dataclass
class Chunk:
    """Consecutive frames of one recording with a fixed set of fish."""

    chunk_id: str
    recording_id: str
    video_id: int
    chunk_number: int
    split: str
    wave: str
    track_ids: list[int]
    frames: list[Frame]

    @property
    def frame_count(self) -> int:
        """Number of frames."""
        return len(self.frames)

    @property
    def n_windows(self) -> int:
        """Number of 10-in 10-out prediction windows at stride 1."""
        return max(0, self.frame_count - 19)


def _fail(chunk_id: str, msg: str, frame: int | None = None) -> None:
    where = f"chunk {chunk_id}" + (f" frame {frame}" if frame is not None else "")
    raise DatasetError(f"{where}: {msg}")


def _read_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    if not path.is_file():
        raise DatasetError(f"{root}: no manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("fps") != 30:
        raise DatasetError(f"{path}: expected schema_version 2 and fps 30")
    if not isinstance(manifest.get("chunks"), list):
        raise DatasetError(f"{path}: no chunks list")
    return manifest


def add_missing_annotations_argument(parser, default: str = "skip") -> None:
    """Add ``--missing-annotations`` to a CLI parser (shared by the evaluation tools)."""
    parser.add_argument(
        "--missing-annotations",
        choices=MISSING_ANNOTATIONS,
        default=default,
        help="chunks without annotations.json: error, skip them (default) or read as no fish",
    )
    parser.add_argument(
        "--missing-images",
        choices=MISSING_IMAGES,
        default=default,
        help="manifest frames without an image file: error, or skip them (default); skipped "
        "frames are dropped and the rest renumbered 1..N (the same in every tool)",
    )


def has_annotations(root: Path, entry: dict) -> bool:
    """Whether the chunk's ``annotations.json`` exists."""
    return (Path(root) / entry["path"] / "annotations.json").is_file()


def _read_boxes(cid: str, ann_path: Path, check: bool) -> dict[str, list[Box]]:
    """Read annotations.json into boxes grouped by image filename."""
    if not ann_path.is_file():
        _fail(cid, f"missing {ann_path}")
    by_image: dict[str, list[Box]] = defaultdict(list)
    for r in json.loads(ann_path.read_text(encoding="utf-8")):
        b = r["bbox"]
        box = Box(int(r["track_id"]), b["x"], b["y"], b["width"], b["height"])
        if check:
            c = r["center"]
            if abs(c["x"] - box.cx) > CENTER_TOL or abs(c["y"] - box.cy) > CENTER_TOL:
                _fail(cid, f"center of track {box.track_id} in {r['image']} does not match bbox")
        by_image[r["image"]].append(box)
    return by_image


IO_THREADS = 16  # image headers are read in parallel: one file open each, slow on network disks


def _probe(path: Path) -> tuple[int, int] | None:
    """Image size (width, height), or None when the file does not exist."""
    try:
        with Image.open(path) as im:
            return im.size
    except FileNotFoundError:
        return None


def _read_frames(
    cid: str,
    folder: Path,
    entry: dict,
    by_image: dict[str, list[Box]],
    skip_missing: bool = False,
) -> tuple[list[Frame], int]:
    """Build frames in manifest order, popping their boxes from by_image.

    With ``skip_missing`` a frame whose image is not on disk is dropped, and the remaining
    frames are renumbered 1..N (``source_number`` keeps the original). Returns the frames and
    the number dropped.
    """
    frames, dropped = [], 0
    paths = [folder / "images" / f["image"] for f in entry["frames"]]
    with ThreadPoolExecutor(IO_THREADS) as pool:
        sizes = list(pool.map(_probe, paths))
    for f, path, size in zip(entry["frames"], paths, sizes, strict=True):
        if size is None:
            if not skip_missing:
                _fail(cid, f"missing image {path}", f["number"])
            by_image.pop(f["image"], None)
            dropped += 1
            continue
        width, height = size
        boxes = by_image.pop(f["image"], [])
        number = len(frames) + 1 if skip_missing else f["number"]
        frames.append(Frame(number, path.resolve(), f["source_number"], width, height, boxes))
    return frames, dropped


def _load_chunk(
    root: Path,
    entry: dict,
    check: bool,
    default_wave: str = "",
    empty_ok: bool = False,
    skip_images: bool = False,
) -> tuple[Chunk, int]:
    """Load and optionally validate one manifest chunk entry.

    ``empty_ok`` reads a chunk without annotations.json as having no boxes; ``skip_images``
    drops frames without an image file. Returns the chunk and the number of frames dropped.
    """
    cid = entry["chunk_id"]
    folder = root / entry["path"]
    if empty_ok and not (folder / "annotations.json").is_file():
        by_image: dict[str, list[Box]] = {}
    else:
        by_image = _read_boxes(cid, folder / "annotations.json", check)
    frames, dropped = _read_frames(cid, folder, entry, by_image, skip_images)
    if check and by_image:
        _fail(cid, f"annotations for images not in the manifest: {sorted(by_image)[:3]}")
    if entry["frame_count"] != len(frames) + dropped:
        _fail(cid, f"frame_count {entry['frame_count']} but {len(frames) + dropped} frames listed")
    chunk = Chunk(
        chunk_id=cid,
        recording_id=entry["recording_id"],
        video_id=entry["video_id"],
        chunk_number=entry["chunk_number"],
        split=entry["split"],
        wave=entry.get("wave", default_wave),
        track_ids=list(entry["track_ids"]),
        frames=frames,
    )
    if check:
        _check_chunk(chunk)
    return chunk, dropped


def _check_chunk(chunk: Chunk) -> None:
    """Check frame order, fish identities and box geometry."""
    cid = chunk.chunk_id
    if chunk.split not in SPLITS:
        _fail(cid, f"unknown split {chunk.split}")
    expected = sorted(chunk.track_ids)
    for i, frame in enumerate(chunk.frames, 1):
        if frame.number != i:
            _fail(cid, f"frames out of order, expected number {i}", frame.number)
        ids = sorted(b.track_id for b in frame.boxes)
        if ids != expected:
            _fail(cid, f"track_ids {ids} but the manifest lists {expected}", frame.number)
        for b in frame.boxes:
            if b.w <= 0 or b.h <= 0:
                _fail(cid, f"track {b.track_id} has an empty box", frame.number)
            if b.x < 0 or b.y < 0 or b.x + b.w > frame.width or b.y + b.h > frame.height:
                _fail(cid, f"track {b.track_id} box lies outside the image", frame.number)


def load_release(
    roots: str | Path | list[str | Path],
    split: str | None = None,
    check: bool = True,
    progress: Callable[[int, int, Chunk], None] | None = None,
    missing_annotations: str = "error",
    missing_images: str = "error",
    limit: int | None = None,
    chunk_ids: Iterable[str] | None = None,
) -> list[Chunk]:
    """Load every chunk of one or more release roots (one per wave), optionally one split.

    ``progress(done, total, chunk)`` is called after each chunk loads, if given.
    ``missing_annotations`` says what to do with a chunk that has no annotations.json:
    ``error`` (default) fails, ``skip`` leaves the chunk out (a warning counts them) and
    ``empty`` loads it with no boxes. ``missing_images`` says what to do with a manifest frame
    whose image file is absent: ``error`` (default) fails; ``skip`` drops the frame, renumbers the
    rest 1..N and leaves out chunks that end up with no frames (a warning counts both).
    ``limit`` loads only the first N chunks by chunk id (the others are never opened, which
    matters on a big release); ``release_chunks`` in ``trackan.track.sequences`` picks the same.
    ``chunk_ids`` loads only those chunks (the rest are never opened).
    """
    wanted = None if chunk_ids is None else set(chunk_ids)
    if missing_annotations not in MISSING_ANNOTATIONS:
        raise ValueError(f"missing_annotations must be one of {MISSING_ANNOTATIONS}")
    if missing_images not in MISSING_IMAGES:
        raise ValueError(f"missing_images must be one of {MISSING_IMAGES}")
    frames_dropped, chunks_emptied = 0, 0
    if isinstance(roots, (str, Path)):
        roots = [roots]
    chunks: dict[str, Chunk] = {}
    frames_seen: dict[tuple[str, int], str] = {}
    pending: list[tuple[Path, str, dict]] = []
    for root in map(Path, roots):
        manifest = _read_manifest(root)
        entries = [
            e
            for e in manifest["chunks"]
            if (split is None or e["split"] == split)
            and (wanted is None or e["chunk_id"] in wanted)
        ]
        if missing_annotations == "skip":
            kept = [e for e in entries if has_annotations(root, e)]
            if len(kept) < len(entries):
                warnings.warn(
                    f"{root}: skipped {len(entries) - len(kept)} of {len(entries)} chunks "
                    "without annotations.json",
                    stacklevel=2,
                )
            entries = kept
        pending += [(root, str(manifest.get("release_id", "")), e) for e in entries]
    if limit is not None:
        pending.sort(key=lambda item: item[2]["chunk_id"])
    for done, (root, release_id, entry) in enumerate(pending, 1):
        if limit is not None and len(chunks) >= limit:
            break
        cid = entry["chunk_id"]
        if cid in chunks:
            raise DatasetError(f"chunk {cid}: appears in more than one release root")
        chunk, dropped = _load_chunk(
            root,
            entry,
            check,
            release_id,
            empty_ok=missing_annotations == "empty",
            skip_images=missing_images == "skip",
        )
        frames_dropped += dropped
        if not chunk.frames:
            chunks_emptied += 1
            continue
        for f in chunk.frames:
            key = (chunk.recording_id, f.source_number)
            if key in frames_seen:
                raise DatasetError(
                    f"chunk {cid}: source frame {f.source_number} of recording "
                    f"{chunk.recording_id} is also in chunk {frames_seen[key]}"
                )
            frames_seen[key] = cid
        chunks[cid] = chunk
        if progress is not None:
            progress(done, len(pending), chunk)
    if frames_dropped:
        warnings.warn(
            f"dropped {frames_dropped} manifest frames without an image file"
            + (f" and {chunks_emptied} chunks left with no frames" if chunks_emptied else ""),
            stacklevel=2,
        )
    return sorted(chunks.values(), key=lambda c: c.chunk_id)


def chunks_by_recording(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    """Group chunks by source recording, each list in time order."""
    groups: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        groups[c.recording_id].append(c)
    return {k: sorted(v, key=lambda c: c.frames[0].source_number) for k, v in groups.items()}


def select_chunks(
    chunks: Iterable[Chunk],
    splits: Iterable[str] = ("train", "validate"),
    waves: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
) -> list[Chunk]:
    """Keep chunks in the given splits and waves, minus excluded chunk, recording or video ids."""
    splits, drop = set(splits), set(exclude)
    waves = None if waves is None else set(waves)
    return [
        c
        for c in chunks
        if c.split in splits
        and (waves is None or c.wave in waves)
        and not drop & {c.chunk_id, c.recording_id, str(c.video_id)}
    ]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Print a one-line summary per chunk")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--split", choices=SPLITS)
    add_missing_annotations_argument(parser)
    parser.add_argument("--no-check", action="store_true", help="skip release validation")
    args = parser.parse_args()
    chunks = load_release(
        args.roots,
        args.split,
        check=not args.no_check,
        missing_annotations=args.missing_annotations,
        missing_images=args.missing_images,
    )
    for c in chunks:
        f0 = c.frames[0]
        print(
            f"{c.chunk_id} {c.split:8s} wave={c.wave} frames={c.frame_count} "
            f"fish={len(c.track_ids)} size={f0.width}x{f0.height} windows={c.n_windows}"
        )
    print(f"{len(chunks)} chunks, {sum(c.frame_count for c in chunks)} frames")


if __name__ == "__main__":
    main()
