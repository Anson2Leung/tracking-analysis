"""Score tracking output against ground truth with TrackEval (HOTA, MOTA, IDF1).

Inputs are the tracking data and the ground truth:

* ``--tracks DIR``: one file per sequence, ``DIR/<sequence>.txt`` in MOT format
  (``frame,id,left,top,width,height,conf,...``), or ``DIR/<sequence>.json`` /
  ``DIR/tracks.json`` with records ``{"sequence", "frame", "track_id", "bbox": [x, y, w, h]}``
  (optional ``"score"``). Sequence names are the release chunk ids.
* ground truth, either ``--release-root ROOT [ROOT ...]`` (built on the fly with
  ``trackan.data.mot``) or ``--gt-root`` (an existing ``gt/mot_challenge`` folder).

    uv run python -m trackan.score.track --release-root data/shard_4 --split validate \\
      --tracks runs/tracks/iou
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trackan.data.mot import BENCHMARK, convert, write_tracker
from trackan.data.release import SPLITS, add_missing_annotations_argument, load_release

CLASS = "pedestrian"  # trackan.data.mot writes fish as class 1, which TrackEval calls pedestrian
TRACKER = "tracker"
COMBINED = "COMBINED"
COLUMNS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")

# Every metric kept per sequence, by TrackEval metric group. Array-valued HOTA fields are
# averaged over the alpha thresholds. Counts are reported as integers.
METRIC_FIELDS = {
    "HOTA": ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"),
    "CLEAR": (
        "MOTA", "MOTP", "MODA", "sMOTA", "CLR_Re", "CLR_Pr", "CLR_F1", "MTR", "PTR", "MLR",
        "MT", "PT", "ML", "Frag", "IDSW", "CLR_TP", "CLR_FN", "CLR_FP",
    ),
    "Identity": ("IDF1", "IDP", "IDR", "IDTP", "IDFN", "IDFP"),
    "Count": ("Dets", "GT_Dets", "IDs", "GT_IDs"),
}  # fmt: skip
COUNT_FIELDS = frozenset(
    {"MT", "PT", "ML", "Frag", "IDSW", "CLR_TP", "CLR_FN", "CLR_FP", "IDTP", "IDFN", "IDFP"}
    | set(METRIC_FIELDS["Count"])
)
FULL_COLUMNS = (
    "HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDP", "IDR",
    "IDSW", "Frag", "MT", "ML", "CLR_FP", "CLR_FN",
)  # fmt: skip


class ScoreError(ValueError):
    """Raised when tracks and ground truth cannot be scored together."""


def _trackeval():
    """Import TrackEval with the NumPy aliases it still expects."""
    for name, alias in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, alias)
    try:
        import trackeval
    except ImportError as exc:
        raise ScoreError("TrackEval is not installed; run `uv sync` (dev group)") from exc
    return trackeval


def seqmap_names(gt_root: Path, split: str) -> list[str]:
    """Sequence names listed in the split's seqmap."""
    seqmap = gt_root / "seqmaps" / f"{BENCHMARK}-{split}.txt"
    if not seqmap.is_file():
        raise ScoreError(
            f"{seqmap}: no seqmap for split {split!r}; is --gt-root the mot_challenge folder?"
        )
    return [
        line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()[1:] if line.strip()
    ]


def tracks_from_json(path: Path, out_dir: Path) -> list[Path]:
    """Convert JSON track records into one MOT file per sequence in ``out_dir``."""
    rows: dict[str, list[tuple]] = defaultdict(list)
    records = json.loads(path.read_text(encoding="utf-8"))
    for record in records:
        try:
            x, y, w, h = record["bbox"]
            rows[str(record["sequence"])].append(
                (
                    int(record["frame"]),
                    int(record["track_id"]),
                    x,
                    y,
                    w,
                    h,
                    record.get("score", 1.0),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ScoreError(f"{path}: bad track record {record!r}: {exc}") from exc
    return [write_tracker(out_dir / f"{name}.txt", items) for name, items in rows.items()]


def collect_tracks(tracks: Path, out_dir: Path) -> list[str]:
    """Copy/convert every track file under ``tracks`` into ``out_dir`` as MOT text."""
    if not tracks.is_dir():
        raise ScoreError(f"--tracks is not a directory: {tracks}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for path in sorted(tracks.iterdir()):
        if path.suffix == ".txt":
            shutil.copyfile(path, out_dir / path.name)
            names.append(path.stem)
        elif path.suffix == ".json":
            names += [p.stem for p in tracks_from_json(path, out_dir)]
    if not names:
        raise ScoreError(f"{tracks}: no .txt or .json track files found")
    return names


def _gt_boxes(path: Path) -> dict[int, np.ndarray]:
    """``{frame: [[x, y, w, h], ...]}`` from a MOT ground-truth file (empty if there is none)."""
    boxes: dict[int, list] = defaultdict(list)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cols = line.split(",")
                boxes[int(float(cols[0]))].append([float(v) for v in cols[2:6]])
    return {frame: np.array(items) for frame, items in boxes.items()}


def _best_iou(box: tuple, others: np.ndarray | None) -> float:
    """Highest IoU of one ``(x, y, w, h)`` box against any of ``others``."""
    if others is None:
        return 0.0
    x, y, w, h = box
    width = np.minimum(x + w, others[:, 0] + others[:, 2]) - np.maximum(x, others[:, 0])
    height = np.minimum(y + h, others[:, 1] + others[:, 3]) - np.maximum(y, others[:, 1])
    inter = np.clip(width, 0, None) * np.clip(height, 0, None)
    union = w * h + others[:, 2] * others[:, 3] - inter
    return float(np.max(inter / np.maximum(union, 1e-12)))


def drop_invalid_rows(
    data_dir: Path,
    sizes: dict[str, tuple[float, float]] | None = None,
    tolerance: float = 0.0,
    gt_files: dict[str, Path] | None = None,
) -> dict[str, int]:
    """Remove rows the scoring cannot match and return how many each sequence lost.

    CDC Document 04 counts an invalid box (non-finite, width or height not above zero, or outside
    the image: ``sizes`` maps a sequence to its ``(width, height)``, ``tolerance`` pixels of
    overshoot are allowed) as a false positive, and credits at most one of the boxes that share a
    track id within one frame; the others are identity false positives. The one kept is the box
    with the highest IoU against any ground-truth box of that frame (``gt_files`` maps a sequence
    to its ``gt.txt``), or the first one if there is no ground truth. The rows are dropped from
    the files here and :func:`apply_penalties` adds them back to the false-positive counts.
    """
    removed: dict[str, int] = {}
    for path in sorted(data_dir.glob("*.txt")):
        rows, dropped = [], 0
        size = (sizes or {}).get(path.stem)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cols = line.split(",")
            try:
                frame, track_id = int(float(cols[0])), int(float(cols[1]))
                x, y, w, h = (float(v) for v in cols[2:6])
            except (ValueError, IndexError):
                dropped += 1
                continue
            if not all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
                dropped += 1
                continue
            if size and (
                x < -tolerance
                or y < -tolerance
                or x + w > size[0] + tolerance
                or y + h > size[1] + tolerance
            ):
                dropped += 1
                continue
            rows.append(((frame, track_id), (x, y, w, h), line))

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, (key, _, _) in enumerate(rows):
            groups[key].append(index)
        repeats = {key: members for key, members in groups.items() if len(members) > 1}
        truth = {}
        if repeats and gt_files and path.stem in gt_files:
            truth = _gt_boxes(gt_files[path.stem])
        extra: set[int] = set()
        for (frame, _), members in repeats.items():
            # max() returns the first of equal values, so ties keep the earliest row
            best = max(members, key=lambda i: _best_iou(rows[i][1], truth.get(frame)))
            extra.update(i for i in members if i != best)
        dropped += len(extra)

        if dropped:
            kept = [line for index, (_, _, line) in enumerate(rows) if index not in extra]
            text = "\n".join(kept) + ("\n" if kept else "")
            path.write_text(text, encoding="utf-8")
            removed[path.stem] = dropped
    return removed


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _add_false_positives(row: dict, extra: int) -> None:
    """Add ``extra`` detections that match nothing to one score row, in place."""
    row["Dets"] += extra
    row["CLR_FP"] += extra
    row["IDFP"] += extra
    tp, fp, fn = row["CLR_TP"], row["CLR_FP"], row["CLR_FN"]
    idtp, idfn, idfp = row["IDTP"], row["IDFN"], row["IDFP"]
    row["CLR_Pr"] = _ratio(tp, tp + fp)
    row["CLR_F1"] = _ratio(tp, tp + 0.5 * fn + 0.5 * fp)
    row["MOTA"] = 1 - _ratio(fn + fp + row["IDSW"], row["GT_Dets"])
    row["MODA"] = 1 - _ratio(fn + fp, row["GT_Dets"])
    row["IDP"] = _ratio(idtp, idtp + idfp)
    row["IDF1"] = _ratio(idtp, idtp + 0.5 * idfn + 0.5 * idfp)


def apply_penalties(scores: dict, penalties: dict[str, int]) -> dict:
    """Count dropped rows as false positives (see :func:`drop_invalid_rows`), in place.

    MOTA, MODA, precision, IDP and IDF1 are recomputed from the adjusted counts; the combined
    row gets the total. HOTA, MOTP and sMOTA are left as TrackEval computed them.
    """
    for name, extra in penalties.items():
        if name in scores and extra:
            _add_false_positives(scores[name], extra)
    if COMBINED in scores and penalties:
        _add_false_positives(scores[COMBINED], sum(n for k, n in penalties.items() if k in scores))
    return scores


def evaluate(gt_root: str | Path, trackers_root: str | Path, tracker: str, split: str) -> dict:
    """Run TrackEval and return ``{sequence: {metric: value}}`` plus a ``COMBINED`` entry.

    ``gt_root`` is the ``gt/mot_challenge`` folder written by ``trackan.data.mot`` and the
    tracker files live at ``trackers_root/CDC-<split>/<tracker>/data/<sequence>.txt``.
    """
    trackeval = _trackeval()
    gt_root, trackers_root = Path(gt_root), Path(trackers_root)
    expected = seqmap_names(gt_root, split)
    data_dir = trackers_root / f"{BENCHMARK}-{split}" / tracker / "data"
    present = {p.stem for p in data_dir.glob("*.txt")} if data_dir.is_dir() else set()
    missing = sorted(set(expected) - present)
    if missing:
        raise ScoreError(
            f"{len(missing)} of {len(expected)} sequences have no track file in {data_dir}: "
            f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}. "
            "Sequence names must equal the ground-truth chunk ids."
        )
    extra = sorted(present - set(expected))
    if extra:
        print(
            f"warning: ignoring {len(extra)} track file(s) not in the seqmap: {extra[:5]}",
            file=sys.stderr,
        )

    config = trackeval.Evaluator.get_default_eval_config()
    quiet = ("PRINT_RESULTS", "PRINT_CONFIG", "OUTPUT_SUMMARY", "OUTPUT_DETAILED", "PLOT_CURVES")
    config.update({k: False for k in quiet} | {"USE_PARALLEL": False, "TIME_PROGRESS": False})
    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(gt_root),
            "TRACKERS_FOLDER": str(trackers_root),
            "BENCHMARK": BENCHMARK,
            "SPLIT_TO_EVAL": split,
            "TRACKERS_TO_EVAL": [tracker],
            "PRINT_CONFIG": False,
        }
    )
    metrics = [
        trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
    ]  # TrackEval always adds the Count metrics itself
    results, _ = trackeval.Evaluator(config).evaluate([dataset], metrics)
    raw = results["MotChallenge2DBox"][tracker]
    scores = {}
    for name, result in raw.items():
        cls = result[CLASS]
        row = {}
        for group, fields in METRIC_FIELDS.items():
            for field in fields:
                if field in cls.get(group, {}):
                    value = float(np.mean(cls[group][field]))
                    row[field] = int(round(value)) if field in COUNT_FIELDS else value
        scores["COMBINED" if name == "COMBINED_SEQ" else name] = row
    return scores


def format_table(scores: dict, columns: Sequence[str] = COLUMNS) -> str:
    """Plain-text table, sequences first and the combined score last."""
    names = sorted(n for n in scores if n != COMBINED) + ([COMBINED] if COMBINED in scores else [])
    width = max(len(n) for n in names + ["sequence"])
    lines = [f"{'sequence':<{width}}  " + "  ".join(f"{c:>7}" for c in columns)]
    for name in names:
        row = scores[name]
        cells = [f"{row[c]:7d}" if c in COUNT_FIELDS else f"{row[c] * 100:7.2f}" for c in columns]
        lines.append(f"{name:<{width}}  " + "  ".join(cells))
    return "\n".join(lines)


def score(
    tracks: str | Path,
    split: str,
    release_roots: Sequence[str | Path] | None = None,
    gt_root: str | Path | None = None,
    limit: int | None = None,
    missing_annotations: str = "skip",
    min_frames: int = 2,
    missing_images: str = "skip",
    bounds_tolerance: float | None = 0.0,
    chunk_ids: Sequence[str] | None = None,
) -> dict:
    """Score a directory of track files against a release or a prebuilt ground truth.

    ``bounds_tolerance`` pixels of overshoot are allowed before a box outside the image is
    invalid (``None`` = no check; needs a release, a prebuilt ground truth has no image sizes).
    ``limit`` scores only the first N chunks by id (smoke runs); ``chunk_ids`` only those chunks.
    Chunks shorter than
    ``min_frames`` or without any box cannot be tracked and are left out of the scoring.
    """
    if bool(release_roots) == bool(gt_root):
        raise ScoreError("give exactly one of release roots and gt_root")
    with tempfile.TemporaryDirectory(prefix="trackan-score-") as tmp:
        tmp = Path(tmp)
        if release_roots:
            chunks = sorted(
                load_release(
                    list(release_roots),
                    split=split,
                    check=False,
                    missing_annotations=missing_annotations,
                    missing_images=missing_images,
                    limit=limit,
                    chunk_ids=chunk_ids,
                ),
                key=lambda c: c.chunk_id,
            )[:limit]
            usable = [
                c for c in chunks if c.frame_count >= min_frames and any(f.boxes for f in c.frames)
            ]
            if len(usable) < len(chunks):
                print(
                    f"note: leaving out {len(chunks) - len(usable)} of {len(chunks)} chunks with "
                    f"fewer than {min_frames} frames or no boxes",
                    file=sys.stderr,
                )
            chunks = usable
            if not chunks:
                raise ScoreError(f"no chunks in split {split!r}")
            gt = convert(chunks, tmp / "gt")
        else:
            gt = Path(gt_root)
        trackers_root = tmp / "trackers"
        data_dir = trackers_root / f"{BENCHMARK}-{split}" / TRACKER / "data"
        collect_tracks(Path(tracks), data_dir)
        sizes = None
        if release_roots and bounds_tolerance is not None:
            sizes = {c.chunk_id: (c.frames[0].width, c.frames[0].height) for c in chunks}
        gt_split = gt / f"{BENCHMARK}-{split}"
        gt_files = {p.stem: gt_split / p.stem / "gt" / "gt.txt" for p in data_dir.glob("*.txt")}
        penalties = drop_invalid_rows(data_dir, sizes, bounds_tolerance or 0.0, gt_files)
        if penalties:
            print(
                f"note: dropped {sum(penalties.values())} invalid or duplicate-id track rows "
                "and counted them as false positives",
                file=sys.stderr,
            )
        return apply_penalties(evaluate(gt, trackers_root, TRACKER, split), penalties)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracks", required=True, type=Path, help="directory of track files")
    parser.add_argument(
        "--release-root", nargs="+", help="release root(s) to build ground truth from"
    )
    parser.add_argument("--gt-root", type=Path, help="prebuilt gt/mot_challenge folder")
    parser.add_argument("--split", default="validate", choices=SPLITS)
    parser.add_argument("--json", type=Path, help="also write the scores to this JSON file")
    parser.add_argument(
        "--metrics",
        choices=("basic", "full"),
        default="basic",
        help="columns to print (the JSON always holds every metric)",
    )
    parser.add_argument("--max-sequences", type=int, help="only the first N chunks by id")
    parser.add_argument(
        "--chunks",
        nargs="+",
        metavar="ID",
        help="only these chunks (default: every chunk of the split)",
    )
    add_missing_annotations_argument(parser)
    parser.add_argument(
        "--min-frames", type=int, default=2, help="leave out chunks shorter than this (default 2)"
    )
    parser.add_argument(
        "--bounds-tolerance",
        type=float,
        default=0.0,
        metavar="PX",
        help="pixels a box may stick out of the image before it is invalid (default 0: none)",
    )
    parser.add_argument(
        "--no-bounds-check",
        action="store_true",
        help="do not treat boxes outside the image as invalid",
    )
    args = parser.parse_args(argv)
    try:
        scores = score(
            args.tracks,
            args.split,
            args.release_root,
            args.gt_root,
            args.max_sequences,
            args.missing_annotations,
            args.min_frames,
            args.missing_images,
            None if args.no_bounds_check else args.bounds_tolerance,
            args.chunks,
        )
    except (ScoreError, OSError, ValueError) as exc:
        sys.exit(f"error: {exc}")
    print(format_table(scores, FULL_COLUMNS if args.metrics == "full" else COLUMNS))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
