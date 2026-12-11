"""Do our scorers agree with the team's Document 04 scorer on a frozen baseline?

    python -m trackan.score.crosscheck --base RUNS/baseline-v1 --name ft23-validate \\
      --release-root ROOT --dets-run RUNS/ft23-validate-e10 --out RUNS/crosscheck/ft23

The team's scorer (``trackan.score.doc04_reference``, copied unmodified from CDC-Challenge-2026) and
ours read the same saved detections and tracks of one frozen split, for each detector and the
oracle. Per chunk it compares the detection counts (TP, FP, FN at each IoU threshold) and the
identity counts (IDTP, IDFP, IDFN). Our identity counts are recomputed with the current scorer, so
a frozen score made with older settings (for example a bounds tolerance) shows up as a difference
between the ``frozen`` and ``ours`` columns, not between ``ours`` and ``reference``.

Our tracking score leaves out chunks with fewer than ``MIN_FRAMES`` frames or without boxes;
Document 04 would count every prediction in such a chunk as an identity false positive. The report
shows how many chunks and predictions that is. Needs no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trackan.data.mot import read_rows
from trackan.data.release import load_release
from trackan.score import baseline, detect
from trackan.score.doc04_reference import DetectionScore, f1, sequence_counts
from trackan.score.track import COMBINED, score

MIN_FRAMES = 2  # as ``trackan.score.track.score`` leaves out shorter chunks
LIST = 10  # differing chunks listed per row


def load(release_roots: Sequence[str], split: str, chunk_ids: Sequence[str] | None = None) -> list:
    """Every chunk of the split (or only ``chunk_ids``), as the scorers load them, in id order."""
    chunks = load_release(
        list(release_roots),
        split=split,
        check=False,
        missing_annotations="skip",
        missing_images="skip",
        chunk_ids=chunk_ids,
    )
    return sorted(chunks, key=lambda c: c.chunk_id)


def scored_by_tracking(chunk) -> bool:
    """Whether ``trackan.score.track.score`` keeps the chunk."""
    return chunk.frame_count >= MIN_FRAMES and any(f.boxes for f in chunk.frames)


def _size(chunk) -> tuple[float, float]:
    return float(chunk.frames[0].width), float(chunk.frames[0].height)


def _truth(chunk) -> list[list[tuple[int, np.ndarray]]]:
    return [[(b.track_id, np.array([b.x, b.y, b.w, b.h])) for b in f.boxes] for f in chunk.frames]


def _boxes(rows) -> np.ndarray:
    return np.array([row[1:5] for row in rows], dtype=float).reshape(-1, 4)


def reference_detection(chunk, dets: dict, conf: float) -> np.ndarray:
    """``(threshold, [TP, FP, FN])`` of one chunk from the team's scorer, detections >= conf."""
    width, height = _size(chunk)
    counter = DetectionScore()
    for frame in chunk.frames:
        kept = [row for row in dets.get(frame.number, []) if row[5] >= conf]
        gt = np.array([[b.x, b.y, b.w, b.h] for b in frame.boxes], dtype=float)
        counter.add(_boxes(kept), gt.reshape(-1, 4), width, height)
    c = counter.counter
    return np.stack([c.tp, c.fp, c.fn], axis=1).astype(np.int64)


def reference_identity(chunk, tracks: dict) -> tuple[int, int, int]:
    """``(IDTP, IDFP, IDFN)`` of one chunk from the team's scorer."""
    pred = [
        [(row[0], np.array(row[1:5], dtype=float)) for row in tracks.get(f.number, [])]
        for f in chunk.frames
    ]
    return sequence_counts(pred, _truth(chunk), *_size(chunk))


def _frozen(path: Path, *keys):
    """A value of a frozen result file, or None when the file or key is missing."""
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _sd(counts: np.ndarray) -> float:
    """Mean over thresholds of the pooled F1 from ``(threshold, 3)`` counts."""
    return float(np.mean([f1(*row) for row in counts.tolist()]))


def check_detection(
    base: Path,
    name: str,
    roots: Sequence[str],
    split: str,
    dets_dir: Path,
    detector: str,
    conf: float,
    only: Sequence[str] | None = None,
) -> dict:
    """Ours against the reference for one detector's saved detections."""
    sequences = detect.load_sequences(roots, split, dets_dir, chunk_ids=only)
    chunks = {c.chunk_id: c for c in load(roots, split, only)}
    differing = []
    total_ours = total_ref = np.zeros((len(detect.THRESHOLDS), 3), dtype=np.int64)
    for chunk_id, frames in sequences.items():
        mine = detect.sweep_counts(frames, detect.THRESHOLDS, [conf])[0]
        theirs = reference_detection(
            chunks[chunk_id], read_rows(dets_dir / f"{chunk_id}.txt"), conf
        )
        total_ours, total_ref = total_ours + mine, total_ref + theirs
        if not np.array_equal(mine, theirs):
            differing.append((chunk_id, int(np.abs(mine - theirs).max())))
    frozen = _frozen(base / name / detector / "detection_score.json")
    return {
        "chunks": len(sequences),
        "sd_ours": _sd(total_ours),
        "sd_reference": _sd(total_ref),
        "sd_frozen": frozen["SD"] if frozen and frozen.get("conf") == conf else None,
        "differing": differing,
    }


def check_identity(
    base: Path,
    name: str,
    roots: Sequence[str],
    split: str,
    source: str,
    label: str,
    chunks: list,
    only: Sequence[str] | None = None,
) -> dict:
    """Ours against the reference for one tracker's saved tracks (``source`` may be the oracle)."""
    folder = base / name / source / "tracks" / label
    ours = score(folder, split, release_roots=list(roots), chunk_ids=only)
    kept = [c for c in chunks if scored_by_tracking(c)]
    pooled, differing = np.zeros(3, dtype=np.int64), []
    for chunk in kept:
        counts = reference_identity(chunk, read_rows(folder / f"{chunk.chunk_id}.txt"))
        pooled += counts
        mine = tuple(ours[chunk.chunk_id][k] for k in ("IDTP", "IDFP", "IDFN"))
        if mine != counts:
            differing.append((chunk.chunk_id, mine, counts))
    extra = [0, 0]  # predictions and chunks Document 04 counts but our score leaves out
    for chunk in chunks:
        path = folder / f"{chunk.chunk_id}.txt"
        if not scored_by_tracking(chunk) and path.is_file():
            extra[0] += sum(len(rows) for rows in read_rows(path).values())
            extra[1] += 1
    total = {k: ours[COMBINED][k] for k in ("IDTP", "IDFP", "IDFN")}
    return {
        "chunks": len(kept),
        "idf1_ours": ours[COMBINED]["IDF1"],
        "idf1_reference": f1(*pooled.tolist()),
        "idf1_frozen": _frozen(base / name / source / f"{label}.json", COMBINED, "IDF1"),
        "ours": [total["IDTP"], total["IDFP"], total["IDFN"]],
        "reference": pooled.tolist(),
        "differing": differing,
        "left_out_chunks": extra[1],
        "left_out_predictions": extra[0],
    }


def run(
    base: Path,
    name: str,
    roots: Sequence[str],
    dets_run: Path,
    conf: float = 0.5,
    detectors: Sequence[str] | None = None,
    trackers: Sequence[str] | None = None,
) -> dict:
    """Both comparisons for one frozen split."""
    manifest = json.loads((base / name / "manifest.json").read_text(encoding="utf-8"))
    split = manifest["split"]
    names = list(detectors or manifest["checksums"])
    labels = list(trackers or manifest["trackers"])
    only = manifest.get("chunks")  # a baseline may hold only some chunks of its split
    chunks = load(roots, split, only)
    result: dict = {"split": name, "conf": conf, "detection": {}, "identity": {}}
    for detector in names:
        dets_dir = dets_run / detector / "dets"
        if baseline.checksum(dets_dir) != manifest["checksums"][detector]:
            raise ValueError(f"{dets_dir}: not the baseline's detections")
        print(f"=== {name}: {detector} detection", flush=True)
        result["detection"][detector] = check_detection(
            base, name, roots, split, dets_dir, detector, conf, only
        )
    sources = [*names, baseline.ORACLE] if (base / name / baseline.ORACLE).is_dir() else names
    for source in sources:
        for label in labels:
            print(f"=== {name}: {source} / {label}", flush=True)
            result["identity"][f"{source} / {label}"] = check_identity(
                base, name, roots, split, source, label, chunks, only
            )
    return result


def _cell(value, digits=4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_report(result: dict) -> str:
    """Markdown: counts only, no per-fish data."""
    lines = [
        f"# Scorer cross-check on {result['split']}",
        "",
        "`ours` is this repository's scorer, `reference` the team's `cdc.score.doc04` "
        "(`trackan.score.doc04_reference`), `frozen` the score stored with the baseline "
        "(made with the settings of that time).",
        "",
        f"## Detection (SD at confidence {result['conf']})",
        "",
        "| detector | chunks | SD ours | SD reference | SD frozen | chunks that differ |",
        "|---|---|---|---|---|---|",
    ]
    for detector, r in result["detection"].items():
        lines.append(
            f"| {detector} | {r['chunks']} | {_cell(r['sd_ours'])} | {_cell(r['sd_reference'])} | "
            f"{_cell(r['sd_frozen'])} | {len(r['differing'])} |"
        )
    lines += [
        "",
        "## Tracking (pooled IDF1, percent)",
        "",
        "| source / tracker | chunks | IDF1 ours | IDF1 reference | IDF1 frozen | "
        "IDTP/IDFP/IDFN ours | IDTP/IDFP/IDFN reference | chunks that differ | "
        "chunks left out by ours | predictions in them |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, r in result["identity"].items():
        frozen = None if r["idf1_frozen"] is None else r["idf1_frozen"] * 100
        lines.append(
            f"| {key} | {r['chunks']} | {_cell(r['idf1_ours'] * 100, 2)} | "
            f"{_cell(r['idf1_reference'] * 100, 2)} | {_cell(frozen, 2)} | "
            f"{'/'.join(map(str, r['ours']))} | {'/'.join(map(str, r['reference']))} | "
            f"{len(r['differing'])} | {r['left_out_chunks']} | {r['left_out_predictions']} |"
        )
    problems = [
        (f"detection {d}", r["differing"]) for d, r in result["detection"].items() if r["differing"]
    ] + [(f"tracking {k}", r["differing"]) for k, r in result["identity"].items() if r["differing"]]
    lines.append("")
    if not problems:
        lines.append("**Verdict:** the counts agree for every chunk.")
    for title, items in problems:
        lines += ["", f"### Differences: {title} ({len(items)} chunks)", ""]
        lines += [f"- {item}" for item in items[:LIST]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, type=Path, help="frozen baseline folder")
    parser.add_argument("--name", required=True, help="split name in the baseline")
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--dets-run", required=True, type=Path, help="folder with <detector>/dets")
    parser.add_argument("--conf", type=float, default=0.5, help="detection cut-off (default 0.5)")
    parser.add_argument("--detectors", nargs="+", help="default: every detector of the baseline")
    parser.add_argument("--trackers", nargs="+", help="tracker labels (default: all)")
    parser.add_argument("--out", required=True, type=Path, help="folder for the report")
    args = parser.parse_args(argv)
    try:
        result = run(
            args.base,
            args.name,
            args.release_root,
            args.dets_run,
            args.conf,
            args.detectors,
            args.trackers,
        )
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"error: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "crosscheck.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    text = format_report(result)
    (args.out / "crosscheck.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
