"""Official detection score: mean F1 across IoU thresholds (not average precision).

    SD = (1 / |T|) * sum over tau in T of F1(tau)

``|T|`` is 8. For each threshold ``tau`` a detection is a true positive when it overlaps a
ground-truth box with IoU >= ``tau`` in an optimal one-to-one matching (most matches first,
then the largest total IoU, as in CDC Document 04; scores only decide the cut-off). Counts
are summed over every frame of every sequence, then ``F1 = 2 TP / (2 TP + FP + FN)``, which
equals the harmonic mean of precision and recall. A frame with neither boxes nor detections
adds nothing; a score of 0 results when there are no true positives at all.

The IoU thresholds are not listed in the task text we have, so they are an argument:
the default is the eight values 0.50, 0.55, ..., 0.85 (``--thresholds`` to change them).
Detections below ``--conf`` are dropped first (F1 depends on the operating point);
``--sweep-conf`` also reports the best SD over a grid of confidence cut-offs, which is
for tuning the cut-off on validation data only.

Inputs are one MOT det file per sequence (``--detections DIR``, ``DIR/<chunk>.txt``, as
written by ``trackan.track.write_detections``) and the ground truth of a release:

    uv run python -m trackan.score.detect --release-root data/shard_4 --split validate \\
      --detections runs/rfdetr/dets --conf 0.5 --sweep-conf --json runs/rfdetr/detection.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackan.data.mot import read_rows
from trackan.data.release import SPLITS, add_missing_annotations_argument, load_release

BOUNDS_TOLERANCE = 0.0  # pixels a box may stick out of the image; Document 04 allows none
THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(8))  # 0.50 ... 0.85
CONF_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 ... 0.95


class DetectScoreError(ValueError):
    """Raised when detections and ground truth cannot be scored together."""


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of two ``(N, >=4)`` / ``(M, >=4)`` arrays of ``x1, y1, x2, y2`` boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    ious = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    # Document 04: a box with non-finite coordinates or no positive width and height is invalid;
    # it cannot match anything (it then counts as a false positive).
    ious[~_valid_boxes(a), :] = 0.0
    ious[:, ~_valid_boxes(b)] = 0.0
    return np.nan_to_num(ious)


def mask_outside(det: np.ndarray, width: float, height: float, tolerance: float) -> np.ndarray:
    """Make detections outside the image invalid (zero width), return how many there were.

    CDC Document 04 treats a box outside the permitted image bounds as invalid: it cannot
    match a fish and counts as a false positive. ``det`` rows are ``x1, y1, x2, y2, ...`` and
    are changed in place; ``tolerance`` pixels of overshoot are allowed (default none).
    """
    outside = (
        (det[:, 0] < -tolerance)
        | (det[:, 1] < -tolerance)
        | (det[:, 2] > width + tolerance)
        | (det[:, 3] > height + tolerance)
    )
    det[outside, 2] = det[outside, 0]
    return int(outside.sum())


def _valid_boxes(boxes: np.ndarray) -> np.ndarray:
    """Rows of ``x1, y1, x2, y2`` that are finite with positive width and height."""
    xy = boxes[:, :4]
    with np.errstate(invalid="ignore"):
        return np.isfinite(xy).all(axis=1) & (xy[:, 2] > xy[:, 0]) & (xy[:, 3] > xy[:, 1])


def match_frame(gt: np.ndarray, det: np.ndarray, tau: float) -> tuple[int, int, int]:
    """(TP, FP, FN) of one frame. ``det`` rows are ``x1, y1, x2, y2, score``."""
    if len(det) == 0:
        return 0, 0, len(gt)
    tp = optimal_matches(iou_matrix(det, gt), tau)
    return tp, len(det) - tp, len(gt) - tp


def optimal_matches(ious: np.ndarray, tau: float) -> int:
    """Number of one-to-one matches with IoU >= ``tau`` (detections x ground truth).

    The matching maximizes the number of matches first and the total IoU of the matched
    pairs second, independent of detection scores. Weights are ``BIG + IoU`` for admissible
    pairs, with ``BIG`` above any possible IoU total, so the assignment solver cannot trade a
    match for IoU.
    """
    if ious.size == 0:
        return 0
    admissible = ious >= tau
    if not admissible.any():
        return 0
    weights = np.where(admissible, ious + (min(ious.shape) + 1.0), 0.0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return int(admissible[rows, cols].sum())


def sweep_counts(
    frames: Sequence[tuple[np.ndarray, np.ndarray]],
    thresholds: Sequence[float],
    confs: Sequence[float],
) -> np.ndarray:
    """``[conf, threshold] -> (TP, FP, FN)`` pooled over the frames, as an int array.

    Optimal matching of a frame depends on which detections are kept, so each distinct set
    of kept detections (one per cut-off that changes it) is matched once per IoU threshold.
    """
    totals = np.zeros((len(confs), len(thresholds), 3), dtype=np.int64)
    cuts = -np.asarray(confs, dtype=float)
    for gt, det in frames:
        n_gt = len(gt)
        if len(det):
            order = np.argsort(-det[:, 4], kind="stable")
            ious = iou_matrix(det[order], gt)
            kept = np.searchsorted(-det[order, 4], cuts, side="right")  # detections >= conf
        else:
            ious, kept = np.zeros((0, n_gt)), np.zeros(len(confs), dtype=np.int64)
        solved: dict[tuple[int, int], int] = {}
        for ci, count in enumerate(kept.tolist()):
            for ti, tau in enumerate(thresholds):
                key = (count, ti)
                if key not in solved:
                    solved[key] = optimal_matches(ious[:count], tau)
                hits = solved[key]
                totals[ci, ti, 0] += hits
                totals[ci, ti, 1] += count - hits
                totals[ci, ti, 2] += n_gt - hits
    return totals


def result_from_counts(counts: np.ndarray, thresholds: Sequence[float], conf: float) -> dict:
    """Per-threshold F1/precision/recall and ``SD`` from ``(threshold, 3)`` TP/FP/FN counts."""
    per_threshold = {}
    for tau, (tp, fp, fn) in zip(thresholds, counts.tolist(), strict=True):
        per_threshold[f"{tau:.2f}"] = {
            "F1": f1_from_counts(tp, fp, fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "TP": tp,
            "FP": fp,
            "FN": fn,
        }
    sd = float(np.mean([v["F1"] for v in per_threshold.values()]))
    return {"SD": sd, "conf": conf, "thresholds": per_threshold}


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """``2 TP / (2 TP + FP + FN)``, 0 when there is nothing to count."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def score_frames(
    frames: Sequence[tuple[np.ndarray, np.ndarray]],
    thresholds: Sequence[float] = THRESHOLDS,
    conf: float = 0.0,
) -> dict:
    """Score ``(gt, det)`` frame pairs; return per-threshold F1/precision/recall and ``SD``."""
    counts = sweep_counts(frames, thresholds, [conf])[0]
    return result_from_counts(counts, thresholds, conf)


def _xyxy(rows) -> np.ndarray:
    """(id, x, y, w, h, conf) rows -> (N, 5) x1, y1, x2, y2, conf."""
    return np.asarray([(x, y, x + w, y + h, c) for _, x, y, w, h, c in rows], dtype=float).reshape(
        (-1, 5)
    )


def load_frames(*args, **kwargs) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(gt, det)`` for every frame of every chunk; see :func:`load_sequences`."""
    return [frame for frames in load_sequences(*args, **kwargs).values() for frame in frames]


def bootstrap_sd(
    per_sequence: dict[str, dict[str, Sequence[int]]], resamples: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of SD when chunks are resampled with replacement.

    ``per_sequence[chunk][tau] = [TP, FP, FN]``; counts are pooled over the resampled chunks
    exactly as in the score itself.
    """
    names = sorted(per_sequence)
    taus = list(per_sequence[names[0]])
    counts = np.array([[per_sequence[n][t] for t in taus] for n in names], dtype=float)  # (S,T,3)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        total = counts[rng.integers(0, len(names), len(names))].sum(axis=0)  # (T, 3)
        denominator = 2 * total[:, 0] + total[:, 1] + total[:, 2]
        f1 = np.divide(2 * total[:, 0], denominator, out=np.zeros(len(taus)), where=denominator > 0)
        values.append(f1.mean())
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def load_sequences(
    release_roots: Sequence[str | Path],
    split: str,
    detections: str | Path,
    limit: int | None = None,
    missing_annotations: str = "skip",
    missing_images: str = "skip",
    bounds_tolerance: float | None = BOUNDS_TOLERANCE,
    chunk_ids: Sequence[str] | None = None,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """``{chunk id: [(gt, det) per frame]}``, detections read per chunk.

    Detections outside the image (more than ``bounds_tolerance`` pixels; ``None`` = no check)
    are made invalid, so they count as false positives; the number is printed to stderr.
    """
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
    if not chunks:
        raise DetectScoreError(f"no chunks in split {split!r}")
    sequences: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    outside = 0
    for chunk in chunks:
        frames = sequences.setdefault(chunk.chunk_id, [])
        path = Path(detections) / f"{chunk.chunk_id}.txt"
        if not path.is_file():
            raise DetectScoreError(f"missing detections for sequence {chunk.chunk_id}: {path}")
        by_frame = read_rows(path)
        extra = sorted(f for f in by_frame if not 1 <= f <= chunk.frame_count)
        if extra:
            raise DetectScoreError(
                f"{path}: frames {extra[:5]} outside 1..{chunk.frame_count} (wrong release?)"
            )
        for number, frame in enumerate(chunk.frames, start=1):
            gt = np.asarray([(b.x, b.y, b.x + b.w, b.y + b.h) for b in frame.boxes], dtype=float)
            det = _xyxy(by_frame.get(number, []))
            if bounds_tolerance is not None:
                outside += mask_outside(det, frame.width, frame.height, bounds_tolerance)
            frames.append((gt.reshape((-1, 4)), det))
    if outside:
        print(
            f"note: {outside} detection(s) lie outside the image and count as false positives "
            "(Document 04: invalid boxes)",
            file=sys.stderr,
        )
    return sequences


def format_table(result: dict) -> str:
    """Plain-text table: F1, precision and recall per IoU threshold, then the mean F1."""
    lines = [f"{'IoU':>6}  {'F1':>7}  {'prec':>7}  {'recall':>7}  {'TP':>8}  {'FP':>8}  {'FN':>8}"]
    for tau, v in result["thresholds"].items():
        lines.append(
            f"{tau:>6}  {v['F1']:7.4f}  {v['precision']:7.4f}  {v['recall']:7.4f}  "
            f"{v['TP']:8d}  {v['FP']:8d}  {v['FN']:8d}"
        )
    lines.append(
        f"SD (mean F1 over {len(result['thresholds'])} IoU thresholds) = {result['SD']:.4f}"
    )
    lines.append(f"confidence cut-off: {result['conf']}")
    return "\n".join(lines)


def frozen_conf(path: Path) -> float:
    """The cut-off a detection JSON chose: its swept ``best_conf``, else the ``conf`` it used."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(data["sweep"]["best_conf"] if "sweep" in data else data["conf"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--split", default="validate", choices=SPLITS)
    parser.add_argument("--detections", required=True, type=Path, help="DIR of <chunk>.txt files")
    parser.add_argument("--conf", type=float, default=0.5, help="confidence cut-off (default 0.5)")
    parser.add_argument(
        "--conf-from",
        type=Path,
        metavar="JSON",
        help="take the cut-off from another run's detection JSON (its sweep's best_conf, "
        "else its conf) instead of --conf: freezes the cut-off chosen on one split",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(THRESHOLDS),
        help="IoU thresholds (default: 0.50 to 0.85 step 0.05)",
    )
    parser.add_argument(
        "--sweep-conf", action="store_true", help="also report the best cut-off on a 0.05 grid"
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
        "--bounds-tolerance",
        type=float,
        default=BOUNDS_TOLERANCE,
        metavar="PX",
        help="pixels a box may stick out of the image before it is invalid "
        f"(default {BOUNDS_TOLERANCE})",
    )
    parser.add_argument(
        "--no-bounds-check",
        action="store_true",
        help="do not treat boxes outside the image as invalid",
    )
    parser.add_argument("--json", type=Path, help="also write the result to this JSON file")
    args = parser.parse_args(argv)
    if args.conf_from:
        try:
            args.conf = frozen_conf(args.conf_from)
        except (OSError, ValueError, KeyError) as exc:
            sys.exit(f"error: --conf-from {args.conf_from}: {exc}")
    try:
        sequences = load_sequences(
            args.release_root,
            args.split,
            args.detections,
            args.max_sequences,
            args.missing_annotations,
            args.missing_images,
            None if args.no_bounds_check else args.bounds_tolerance,
            args.chunks,
        )
    except (DetectScoreError, OSError, ValueError) as exc:
        sys.exit(f"error: {exc}")
    # One matching pass per chunk gives the counts for the chosen cut-off and, when asked, for
    # the whole confidence grid; pooled counts are the sum over chunks.
    confs = [args.conf, *CONF_GRID] if args.sweep_conf else [args.conf]
    by_sequence = {
        name: sweep_counts(seq, args.thresholds, confs) for name, seq in sequences.items()
    }
    total = sum(by_sequence.values())
    result = result_from_counts(total[0], args.thresholds, args.conf)
    if args.conf_from:
        result["conf_from"] = str(args.conf_from)
    # TP/FP/FN per chunk and IoU threshold, so confidence intervals can be bootstrapped later
    result["per_sequence"] = {
        name: {f"{tau:.2f}": counts[0, ti].tolist() for ti, tau in enumerate(args.thresholds)}
        for name, counts in by_sequence.items()
    }
    print(format_table(result))
    if args.sweep_conf:
        sweep = {
            c: result_from_counts(total[ci], args.thresholds, c)["SD"]
            for ci, c in enumerate(CONF_GRID, start=1)
        }
        best = max(sweep, key=sweep.get)
        print(
            f"best SD on the confidence grid: {sweep[best]:.4f} at conf {best} (tune on validate)"
        )
        result["sweep"] = {"SD_by_conf": sweep, "best_conf": best, "best_SD": sweep[best]}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
