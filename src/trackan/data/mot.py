"""Converter from the official release to MOTChallenge ground truth, plus a tracker writer."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from trackan.data.release import SPLITS, Box, Chunk, load_release

BENCHMARK = "CDC"
FPS = 30
ID_MAP = "id_map.json"


class ConvertError(ValueError):
    """Raised when the release cannot be written as MOTChallenge files."""


def id_map(chunk: Chunk) -> dict[int, int]:
    """Map official track_ids to per-chunk ids 1..n in sorted order."""
    return {tid: i for i, tid in enumerate(sorted(chunk.track_ids), 1)}


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def gt_lines(chunk: Chunk) -> list[str]:
    """MOT gt lines: frame, id, left, top, width, height, flag 1, class 1, visibility 1."""
    ids = id_map(chunk)
    lines = []
    for frame in chunk.frames:
        for b in sorted(frame.boxes, key=lambda b: ids[b.track_id]):
            box = ",".join(_num(v) for v in (b.x, b.y, b.w, b.h))
            lines.append(f"{frame.number},{ids[b.track_id]},{box},1,1,1")
    return lines


def tracker_lines(rows: Iterable[tuple[int, int, float, float, float, float, float]]) -> list[str]:
    """MOT tracker lines from (frame, id, left, top, width, height, conf), with -1 for x, y, z."""
    return [
        f"{f},{i},{','.join(_num(v) for v in (x, y, w, h))},{_num(conf)},-1,-1,-1"
        for f, i, x, y, w, h, conf in sorted(rows, key=lambda r: (r[0], r[1]))
    ]


def write_tracker(path: str | Path, rows: Iterable[tuple]) -> Path:
    """Write one sequence of tracker output in the MOT format TrackEval reads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in tracker_lines(rows)), encoding="utf-8")
    return path


def detection_lines(rows: Iterable[tuple[int, float, float, float, float, float]]) -> list[str]:
    """MOT det lines from (frame, left, top, width, height, conf); the id column is -1."""
    return [
        f"{f},-1,{','.join(_num(v) for v in (x, y, w, h))},{_num(conf)},-1,-1,-1"
        for f, x, y, w, h, conf in sorted(rows, key=lambda r: r[0])
    ]


def write_detections(path: str | Path, rows: Iterable[tuple]) -> Path:
    """Write one sequence of detections (no identities) as a MOT det file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in detection_lines(rows)), encoding="utf-8")
    return path


def read_rows(path: str | Path) -> dict[int, list[tuple[int, float, float, float, float, float]]]:
    """Read a MOT det or track file into {frame: [(id, left, top, width, height, conf)]}.

    The id is -1 for detections without identities and the confidence is 1.0 when the
    file has no confidence column.
    """
    out: dict[int, list[tuple[int, float, float, float, float, float]]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split(",")
        if len(cols) < 6:
            raise ValueError(f"{path}: expected at least 6 comma-separated columns: {line!r}")
        conf = float(cols[6]) if len(cols) > 6 and cols[6].strip() else 1.0
        out[int(float(cols[0]))].append((int(float(cols[1])), *(float(v) for v in cols[2:6]), conf))
    return dict(out)


def read_mot(path: str | Path) -> dict[int, list[Box]]:
    """Read a MOT gt or tracker file into boxes per frame, track_id set to the file's id."""
    out: dict[int, list[Box]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            f, i, x, y, w, h = line.split(",")[:6]
            out[int(f)].append(Box(int(i), float(x), float(y), float(w), float(h)))
    return dict(out)


def read_id_map(path: str | Path) -> dict[int, int]:
    """Read id_map.json back to {MOT id: official track_id}."""
    return {int(k): v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}


def seqinfo(chunk: Chunk) -> str:
    """seqinfo.ini text for one chunk."""
    exts = {f.image.suffix for f in chunk.frames}
    if len(exts) != 1:
        raise ConvertError(f"chunk {chunk.chunk_id}: frames differ in image type")
    # TrackEval never reads imWidth or imHeight, so a chunk whose frames have different sizes
    # (chunks 0620 and 0644 of the competition release) takes the size of its first frame here.
    width, height = chunk.frames[0].width, chunk.frames[0].height
    (ext,) = exts
    return (
        "[Sequence]\n"
        f"name={chunk.chunk_id}\n"
        "imDir=img1\n"
        f"frameRate={FPS}\n"
        f"seqLength={chunk.frame_count}\n"
        f"imWidth={width}\n"
        f"imHeight={height}\n"
        f"imExt={ext}\n"
    )


def split_dir(gt_root: Path, split: str) -> Path:
    """Folder TrackEval reads for one split, GT_FOLDER/CDC-split."""
    return gt_root / f"{BENCHMARK}-{split}"


def convert(chunks: Iterable[Chunk], out: str | Path, overwrite: bool = False) -> Path:
    """Write gt/mot_challenge, one sequence per chunk and one seqmap per split; return it."""
    chunks = list(chunks)
    if not chunks:
        raise ConvertError("no chunks left to convert")
    gt_root = Path(out) / "gt" / "mot_challenge"
    if gt_root.exists():
        if not overwrite:
            raise ConvertError(f"{gt_root}: already exists, pass --overwrite to replace it")
        shutil.rmtree(gt_root)
    by_split: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_split[c.split].append(c)
    (gt_root / "seqmaps").mkdir(parents=True)
    for split in (s for s in SPLITS if s in by_split):
        names = []
        for c in sorted(by_split[split], key=lambda c: c.chunk_id):
            seq = split_dir(gt_root, split) / c.chunk_id
            (seq / "gt").mkdir(parents=True)
            (seq / "seqinfo.ini").write_text(seqinfo(c), encoding="utf-8")
            (seq / "gt" / "gt.txt").write_text(
                "".join(line + "\n" for line in gt_lines(c)), encoding="utf-8"
            )
            mapping = {str(mot): tid for tid, mot in id_map(c).items()}
            (seq / "gt" / ID_MAP).write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
            names.append(c.chunk_id)
        seqmap = gt_root / "seqmaps" / f"{BENCHMARK}-{split}.txt"
        seqmap.write_text("name\n" + "".join(n + "\n" for n in names), encoding="utf-8")
    return gt_root


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Convert the release to MOTChallenge ground truth")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--out", required=True, help="output folder, gets gt/mot_challenge/")
    parser.add_argument("--splits", nargs="+", default=["train", "validate"], choices=SPLITS)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing gt folder")
    args = parser.parse_args()
    chunks = [c for c in load_release(args.roots) if c.split in args.splits]
    gt_root = convert(chunks, args.out, args.overwrite)
    for split in args.splits:
        seqmap = gt_root / "seqmaps" / f"{BENCHMARK}-{split}.txt"
        if seqmap.is_file():
            n = len(seqmap.read_text(encoding="utf-8").splitlines()) - 1
            print(f"{split}: {n} sequences -> {split_dir(gt_root, split)}")


if __name__ == "__main__":
    main()
