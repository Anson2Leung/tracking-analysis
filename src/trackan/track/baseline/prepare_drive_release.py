"""Turn the unzipped FishTrack23 release shards into a YOLOX-ready COCO tree.

Input is the directory holding ``shard_1`` ... ``shard_4`` (each a release root
with ``manifest.json`` and ``train/`` or ``validate/`` chunk folders). Output
follows YOLOX's COCO convention and what ``train_yolox.slurm`` checks::

    <out>/train2017/shard_N/<image>.jpg   (symlinks, or copies with --copy)
    <out>/val2017/shard_N/<image>.jpg
    <out>/annotations/instances_train2017.json
    <out>/annotations/instances_val2017.json

Release ``train`` becomes ``train2017`` and ``validate`` becomes ``val2017``;
all boxes are the single class ``fish``. Shards are loaded one at a time because
chunk ids and image filenames restart in every shard. Each shard therefore gets
its own image subfolder (``train2017/shard_N/<image>.jpg``, ``file_name`` is
``shard_N/<image>.jpg``) and its image ids are offset by ``N * 10**8``.

    uv run python -m trackan.track.baseline.prepare_drive_release /path/to/data \
      --out /path/to/fishtrack23_coco

Loading and validating a shard is the slow step, so each finished shard is
cached under ``<out>.cache`` (``--cache-dir`` to change, ``--no-cache`` to
disable). A rerun, for example after an interrupted run and deleting ``--out``,
reuses every cached shard whose manifest and settings are unchanged. Delete the
cache directory to force a fresh load.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import time
from pathlib import Path

from trackan.data.coco import CATEGORIES, ConvertError, build_coco
from trackan.data.release import Chunk, DatasetError, load_release

CACHE_VERSION = 1
# Image ids are 8-digit (< 10**8); shard N adds N * stride so ids never clash across shards.
SHARD_ID_STRIDE = 10**8

# release split -> (YOLOX image folder, annotation file)
SPLIT_MAP = {
    "train": ("train2017", "instances_train2017.json"),
    "validate": ("val2017", "instances_val2017.json"),
}


def find_roots(data_root: Path) -> list[Path]:
    """Return release roots: data_root itself, or its ``shard_*`` children."""
    if (data_root / "manifest.json").is_file():
        return [data_root]
    roots = sorted(p for p in data_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    if not roots:
        raise ConvertError(f"{data_root}: no manifest.json here or in any subfolder")
    return roots


class _Progress:
    """Print a status line at most every few seconds."""

    def __init__(self, label: str, every: float = 10.0) -> None:
        self.label, self.every, self.last = label, every, 0.0
        self.start = time.monotonic()

    def __call__(self, done: int, total: int, extra: str = "") -> None:
        now = time.monotonic()
        if done == total or now - self.last >= self.every:
            self.last = now
            print(f"  {self.label}: {done}/{total} {extra}[{now - self.start:.0f}s]", flush=True)


def _cache_key(root: Path) -> dict:
    stat = (root / "manifest.json").stat()
    return {
        "version": CACHE_VERSION,
        "root": str(root.resolve()),
        "manifest_size": stat.st_size,
        "manifest_mtime_ns": stat.st_mtime_ns,
    }


def _load_cached(root: Path, cache_dir: Path | None, check: bool) -> list[Chunk]:
    """Load one shard, reusing a valid cache. A validated cache also serves --no-check."""
    path = cache_dir / f"{root.name}.pkl" if cache_dir else None
    key = _cache_key(root)
    if path and path.is_file():
        try:
            with path.open("rb") as fh:
                saved = pickle.load(fh)
            if saved["key"] == key and (saved["checked"] or not check):
                print(f"{root.name}: using cached load ({path})", flush=True)
                return saved["chunks"]
            print(f"{root.name}: cache is stale, reloading", flush=True)
        except Exception as exc:  # corrupt or incompatible cache: just reload
            print(f"{root.name}: ignoring unreadable cache ({exc})", flush=True)

    print(f"{root.name}: loading{' and validating' if check else ''}...", flush=True)
    report = _Progress(f"{root.name} chunks")
    chunks = load_release(
        root,
        check=check,
        progress=lambda done, total, chunk: report(done, total, f"(chunk {chunk.chunk_id}) "),
    )
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump({"key": key, "checked": check, "chunks": chunks}, fh)
        tmp.replace(path)
    return chunks


def _place(src: Path, dst: Path, copy: bool) -> None:
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src, dst)
    except OSError:  # e.g. symlinks not permitted; hard link keeps it cheap
        os.link(src, dst)


def prepare(
    data_root: str | Path,
    out: str | Path,
    *,
    copy: bool = False,
    check: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write the YOLOX COCO tree and return the annotation path per release split."""
    data_root, out = Path(data_root), Path(out)
    if not data_root.is_dir():
        raise ConvertError(f"not a directory: {data_root}")
    if out.exists() and any(out.iterdir()):
        raise ConvertError(f"output directory is not empty: {out}; choose a new directory")

    # split -> [(shard name, shard number, chunks)]. Chunk ids and image filenames restart in
    # every shard, so each shard keeps its own image subfolder and image-id range.
    by_split: dict[str, list[tuple[str, int, list[Chunk]]]] = {s: [] for s in SPLIT_MAP}
    for number, root in enumerate(find_roots(data_root), start=1):
        chunks = _load_cached(root, Path(cache_dir) if cache_dir else None, check)
        print(f"{root.name}: {len(chunks)} chunks", flush=True)
        for split in SPLIT_MAP:
            mine = [c for c in chunks if c.split == split]
            if mine:
                by_split[split].append((root.name, number, mine))
    for split, shards in by_split.items():
        if not shards:
            raise ConvertError(f"no chunks in the {split!r} split; YOLOX training needs it")

    (out / "annotations").mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split, (folder, ann_name) in SPLIT_MAP.items():
        shards = by_split[split]
        images: list[dict] = []
        annotations: list[dict] = []
        n_chunks = sum(len(chunks) for _, _, chunks in shards)
        report = _Progress(f"{folder} images")
        total = sum(c.frame_count for _, _, chunks in shards for c in chunks)
        done = 0
        for shard, number, chunks in shards:
            shard_data = build_coco(chunks)  # ids are unique within one shard
            offset = number * SHARD_ID_STRIDE
            for image in shard_data["images"]:
                image["id"] += offset
                image["file_name"] = f"{shard}/{image['file_name']}"
                image["shard"] = shard
                images.append(image)
            for ann in shard_data["annotations"]:
                ann["id"] = len(annotations) + 1
                ann["image_id"] += offset
                annotations.append(ann)
            shard_dir = out / folder / shard
            shard_dir.mkdir(parents=True)
            for chunk in chunks:
                for frame in chunk.frames:
                    _place(frame.image, shard_dir / frame.image.name, copy)
                    done += 1
                    report(done, total)
        data = {
            "info": {"description": "FishTrack23 converted for YOLOX", "version": "1.0"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": CATEGORIES,
        }
        path = out / "annotations" / ann_name
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        written[split] = path
        print(
            f"{split} -> {folder}: {n_chunks} chunks, {len(data['images'])} images, "
            f"{len(data['annotations'])} boxes -> {path}"
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_root", help="directory holding the shard_N release roots")
    parser.add_argument("--out", required=True, help="new, empty output directory")
    parser.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    parser.add_argument(
        "--cache-dir", help="where finished shard loads are cached (default: <out>.cache)"
    )
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the cache")
    parser.add_argument(
        "--no-check", action="store_true", help="skip release validation (faster loading)"
    )
    args = parser.parse_args()
    try:
        out = Path(args.out)
        cache = None if args.no_cache else args.cache_dir or out.with_name(out.name + ".cache")
        prepare(args.data_root, out, copy=args.copy, check=not args.no_check, cache_dir=cache)
    except (ConvertError, DatasetError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
