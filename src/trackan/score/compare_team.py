"""Run the team's code and ours on the same inputs and report where the outputs differ.

    git archive origin/main src/cdc | tar -x -C TEAM          # in a clone of CDC-Challenge-2026
    python -m trackan.score.compare_team --team-src TEAM/src --release-root ROOT --dets DETS \\
      --split validate [--chunks ID ...]

``--team-src`` is a folder that holds the team's ``cdc`` package (an export of its ``main``; nothing
of it is copied into this repository except the vendored ByteTrack). ``--dets`` is a folder of det
files (``trackan.track.write_detections`` output, or made up). The stages compare:

1. the team's ByteTrack: ``cdc.track.perframe.track_chunk`` against ``trackan.track.team_bytetrack``
   through ``run_tracker``, after each side's box clean-up, at every threshold;
2. gap filling: ``perframe.fill_gaps`` against ``reproduce.fill_gaps``;
3. box clean-up: ``write._clamp`` against ``run_tracker.clip_rows`` on boxes inside, across and
   outside the image;
4. the tracking score: ``score_day.score_tracking`` against the team scorer copy and our scorers;
5. the detector's post-processing: ``detect.detect_chunk`` against ``RfdetrTeamDetector`` with the
   same stand-in model;
6. settings: tracker defaults, model layout, minimum score, thresholds;
7. and 8. with ``--rfdetr-checkpoint``: the team's real model and ours on the same frames (box and
   score values), then the team's detections tracked and cleaned by both (needs rfdetr and a GPU).

Every stage prints ``identical`` or ``DIFFERENT`` with the largest difference. Needs no GPU and
no model: the models themselves can only be compared on the cluster.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from trackan.data.mot import read_rows
from trackan.score import reproduce
from trackan.score.crosscheck import load
from trackan.track import run_tracker, team_bytetrack
from trackan.track.detector_backends import RfdetrTeamDetector

MODULES = (
    "cdc.track.perframe",
    "cdc.detect.perframe.detect",
    "cdc.detect.perframe.store",
    "cdc.detect.perframe.train",
    "cdc.detect.perframe.folds",
    "cdc.submit.write",
    "cdc.submit.score_day",
)


def import_team(src: str | Path) -> SimpleNamespace:
    """The team's modules, imported from the ``cdc`` package under ``src``."""
    src = str(Path(src).resolve())
    if not (Path(src) / "cdc").is_dir():
        raise ValueError(f"{src}: no cdc package")
    if src not in sys.path:
        sys.path.insert(0, src)
    return SimpleNamespace(**{m.rsplit(".", 1)[1]: importlib.import_module(m) for m in MODULES})


def _result(name: str, difference: float, note: str = "") -> dict:
    return {"stage": name, "difference": difference, "identical": difference == 0.0, "note": note}


def _team_tracks(team, dets: np.ndarray, frames: int, threshold: float) -> dict:
    """The team's tracks of one chunk at one threshold, before its clean-up."""
    rows = team.perframe.track_chunk(dets, frames, team.perframe.bytetrack_step(threshold))
    return team.store.rows_to_tracks(rows)


def _file_dets(path: Path, frames: int) -> np.ndarray:
    """A det file as the team's ``(N, 6)`` rows: frame index, x1, y1, x2, y2, score."""
    rows = [
        (frame - 1, x, y, x + w, y + h, conf)
        for frame, items in sorted(read_rows(path).items())
        for _, x, y, w, h, conf in items
        if conf >= team_bytetrack.MIN_SCORE
    ]
    out = np.array(rows, dtype=float).reshape(-1, 6)
    if len(out) and out[:, 0].max() >= frames:
        raise ValueError(f"{path}: detections beyond the chunk's {frames} frames")
    return out


def _tracks_to_frames(tracks: dict, frames: int) -> list[list[tuple[int, tuple]]]:
    out: list[list[tuple[int, tuple]]] = [[] for _ in range(frames)]
    for track, boxes in tracks.items():
        for frame, box in boxes.items():
            out[frame].append((int(track), tuple(float(v) for v in box)))
    return [sorted(f) for f in out]


def stage_tracker(team, roots, split, ids, dets_dir, thresholds, work: Path) -> tuple[dict, dict]:
    """Stages 1 and 4: tracks after clean-up and the tracking score, at every threshold."""
    team_chunks = team.score_day.labelled_chunks(Path(roots[0]), split, list(ids))
    ours = {c.chunk_id: c for c in load(roots, split, ids)}
    worst, score_worst = 0.0, 0.0
    for threshold in thresholds:
        folder = work / f"{threshold:.2f}"
        run_tracker.main(
            ["--release-root", *roots, "--split", split, "--detections", str(dets_dir),
             "--tracker", "trackan.track.team_bytetrack:factory",
             "--tracker-param", f"threshold={threshold}", "--chunks", *ids,
             "--out", str(folder), "--overwrite"]
        )  # fmt: skip
        cleaned = {}
        for chunk in team_chunks:
            dets = _file_dets(dets_dir / f"{chunk.chunk_id}.txt", chunk.frame_count)
            tracks = _team_tracks(team, dets, chunk.frame_count, threshold)
            cleaned[chunk.chunk_id], _ = team.write.clean_tracks(chunk, tracks)
            theirs = _tracks_to_frames(cleaned[chunk.chunk_id], chunk.frame_count)
            mine = [[] for _ in range(chunk.frame_count)]
            for frame, items in read_rows(folder / f"{chunk.chunk_id}.txt").items():
                mine[frame - 1] = sorted((tid, (x, y, w, h)) for tid, x, y, w, h, _ in items)
            worst = max(worst, _frame_difference(theirs, mine))
        docs = team.write.tracking_records(team_chunks, cleaned)
        per_frame = team.write.frame_boxes(docs, team_chunks)
        det_team, idf1_team = team.score_day.score_tracking(team_chunks, per_frame)
        det_copy, idf1_copy = reproduce.team_score(list(ours.values()), folder)
        det_ours, idf1_ours = reproduce.our_score(roots, split, ids, folder)
        score_worst = max(
            score_worst,
            abs(det_team - det_copy), abs(idf1_team - idf1_copy),
            abs(det_team - det_ours), abs(idf1_team - idf1_ours),
        )  # fmt: skip
    return (
        _result("1 tracker, boxes and ids after clean-up", worst, f"{len(thresholds)} thresholds"),
        _result("4 tracking score (detection F1 and IDF1)", score_worst),
    )


def _frame_difference(theirs, mine) -> float:
    """Largest box difference, or infinity if the ids or counts differ."""
    worst = 0.0
    for a, b in zip(theirs, mine, strict=True):
        if [t for t, _ in a] != [t for t, _ in b]:
            return float("inf")
        for (_, box_a), (_, box_b) in zip(a, b, strict=True):
            worst = max(worst, float(np.max(np.abs(np.subtract(box_a, box_b)))))
    return worst


def stage_gap_filling(team, seed: int = 0) -> dict:
    """Stage 2: random tracks with gaps."""
    rng = np.random.default_rng(seed)
    rows = []
    for track in range(1, 8):
        frames = sorted(rng.choice(60, size=rng.integers(3, 30), replace=False).tolist())
        for frame in frames:
            rows.append((frame, track, *rng.uniform(0, 300, 2), *rng.uniform(5, 60, 2)))
    rows = np.array(rows, dtype=float)
    theirs = team.perframe.fill_gaps(rows)
    mine = reproduce.fill_gaps(
        [(int(f) + 1, int(t), x, y, w, h, 1.0) for f, t, x, y, w, h in rows.tolist()]
    )
    mine = np.array([(f - 1, t, x, y, w, h) for f, t, x, y, w, h, _ in mine], dtype=float)
    if theirs.shape != mine.shape:
        return _result("2 gap filling", float("inf"), f"{len(theirs)} against {len(mine)} rows")
    return _result("2 gap filling", float(np.max(np.abs(theirs - mine))), f"{len(theirs)} rows")


def stage_clean_up(team, seed: int = 0) -> dict:
    """Stage 3: the team's clamp against ``clip_rows`` on boxes in, across and outside the image."""
    rng = np.random.default_rng(seed)
    width, height = 320.0, 200.0
    worst, count = 0.0, 0
    for _ in range(2000):
        x, y = rng.uniform(-80, 360), rng.uniform(-80, 240)
        w, h = rng.uniform(-5, 120, 2)
        theirs = team.write._clamp(np.array([x, y, w, h]), width, height)
        mine = run_tracker.clip_rows([(1, 1, x, y, w, h, 0.9)], [(int(height), int(width))])
        count += 1
        if theirs is None or not mine:
            if (theirs is None) != (not mine):
                return _result(
                    "3 box clean-up", float("inf"), f"kept differently at {(x, y, w, h)}"
                )
            continue
        worst = max(worst, float(np.max(np.abs(np.array(mine[0][2:6]) - theirs))))
    return _result("3 box clean-up", worst, f"{count} boxes")


class _StandIn:
    """A model that answers like rfdetr's ``predict`` with boxes made from a seed."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def predict(self, images, threshold=0.0, include_source_image=False):
        out = []
        for image in images:
            n = int(self.rng.integers(0, 6))
            xy = self.rng.uniform(0, 100, (n, 2))
            xyxy = np.hstack([xy, xy + self.rng.uniform(4, 40, (n, 2))])
            conf = self.rng.uniform(0, 1, n)
            keep = conf >= threshold
            out.append(SimpleNamespace(xyxy=xyxy[keep], confidence=conf[keep], size=image.size))
        return out


def stage_detector(team, roots, split, ids) -> dict:
    """Stage 5: score floor, batching, box order and numbers of the detector's post-processing."""
    (chunk,) = (c for c in team.score_day.labelled_chunks(Path(roots[0]), split, list(ids[:1])))
    theirs = team.detect.detect_chunk(_StandIn(3), chunk, 8)
    detector = object.__new__(RfdetrTeamDetector)
    detector.model, detector.min_score, detector.batch = _StandIn(3), 0.1, 8
    paths = [f.image for f in chunk.frames]
    found = []
    for start in range(0, len(paths), detector.batch):
        found += detector.detect_paths(paths[start : start + detector.batch])
    mine = np.concatenate(
        [np.column_stack([np.full(len(b), i, float), b]) for i, b in enumerate(found)]
    )
    if theirs.shape != mine.shape:
        return _result(
            "5 detector post-processing", float("inf"), f"{len(theirs)} against {len(mine)}"
        )
    return _result(
        "5 detector post-processing", float(np.max(np.abs(theirs - mine))), "stand-in model"
    )


def stage_settings(team) -> dict:
    """Stage 6: constants that decide how the models and the tracker are run."""
    mine = {
        "tracker defaults": (
            team_bytetrack.LOST_TRACK_BUFFER,
            team_bytetrack.MATCH,
            team_bytetrack.MINIMUM_CONSECUTIVE_FRAMES,
        ),
        "minimum score": team_bytetrack.MIN_SCORE,
        "model layout": tuple(RfdetrTeamDetector.layout.values()),
        "patch": RfdetrTeamDetector.patch,
        "thresholds": reproduce.THRESHOLDS,
    }
    d = team.perframe.DEFAULTS
    theirs = {
        "tracker defaults": (
            d["max_time_lost"], d["minimum_matching_threshold"], d["minimum_consecutive_frames"]
        ),
        "minimum score": team.detect.MIN_SCORE,
        "model layout": tuple(team.train.MODEL.values()),
        "patch": team.train.PATCH,
        "thresholds": tuple(team.folds.THRESHOLDS),
    }  # fmt: skip
    wrong = [k for k in mine if mine[k] != theirs[k]]
    return _result("6 settings", float(len(wrong)), ", ".join(wrong) if wrong else "all equal")


def stage_models(
    team, roots, split, ids, team_model, our_detector, work: Path, threshold: float = 0.65
) -> list[dict]:
    """Stages 7 and 8: the team's model run and ours on the same frames, then tracked end to end.

    ``team_model`` is what ``cdc.detect.perframe.train.build_model`` returns, ``our_detector`` a
    ``RfdetrTeamDetector``; both are given the same image files. Stage 8 tracks the team's own
    detection arrays with the team's code and the same detections, written to det files, with ours.
    """
    from trackan.data.mot import write_detections

    chunks = team.score_day.labelled_chunks(Path(roots[0]), split, list(ids))
    worst_box, worst_count, cleaned = 0.0, 0, {}
    for chunk in chunks:
        theirs = team.detect.detect_chunk(team_model, chunk, 8)
        found = []
        paths = [f.image for f in chunk.frames]
        for start in range(0, len(paths), our_detector.batch):
            found += our_detector.detect_paths(paths[start : start + our_detector.batch])
        mine = np.concatenate(
            [np.column_stack([np.full(len(b), i, float), b]) for i, b in enumerate(found)]
        )
        if theirs.shape != mine.shape:
            worst_count += abs(len(theirs) - len(mine)) or 1
        else:
            worst_box = max(worst_box, float(np.max(np.abs(theirs - mine), initial=0.0)))
        rows = [
            (int(f) + 1, x1, y1, x2 - x1, y2 - y1, s) for f, x1, y1, x2, y2, s in theirs.tolist()
        ]
        write_detections(work / "dets" / f"{chunk.chunk_id}.txt", rows)
        tracks = _team_tracks(team, theirs, chunk.frame_count, threshold)
        cleaned[chunk.chunk_id], _ = team.write.clean_tracks(chunk, tracks)
    run_tracker.main(
        ["--release-root", *roots, "--split", split, "--detections", str(work / "dets"),
         "--tracker", "trackan.track.team_bytetrack:factory",
         "--tracker-param", f"threshold={threshold}", "--chunks", *ids,
         "--out", str(work / "tracks"), "--overwrite"]
    )  # fmt: skip
    end = 0.0
    for chunk in chunks:
        theirs = _tracks_to_frames(cleaned[chunk.chunk_id], chunk.frame_count)
        mine = [[] for _ in range(chunk.frame_count)]
        for frame, items in read_rows(work / "tracks" / f"{chunk.chunk_id}.txt").items():
            mine[frame - 1] = sorted((tid, (x, y, w, h)) for tid, x, y, w, h, _ in items)
        end = max(end, _frame_difference(theirs, mine))
    return [
        _result(
            "7 detector outputs (real model)",
            float("inf") if worst_count else worst_box,
            f"{worst_count} chunks differ in box count" if worst_count else "box and score values",
        ),
        _result(
            "8 team detections, tracked and cleaned (end to end)", end, f"threshold {threshold}"
        ),
    ]


def compare(
    team_src, roots: Sequence[str], split: str, ids: Sequence[str], dets: Path,
    thresholds: Sequence[float] = reproduce.THRESHOLDS,
) -> list[dict]:  # fmt: skip
    """Every stage's result."""
    team = import_team(team_src)
    with tempfile.TemporaryDirectory(prefix="trackan-compare-") as tmp:
        tracker, score = stage_tracker(team, roots, split, ids, dets, thresholds, Path(tmp))
    return [
        tracker,
        stage_gap_filling(team),
        stage_clean_up(team),
        score,
        stage_detector(team, roots, split, ids),
        stage_settings(team),
    ]


def format_results(results: list[dict]) -> str:
    """Markdown table of the stages."""
    lines = ["| stage | result | largest difference | note |", "|---|---|---|---|"]
    for r in results:
        verdict = "identical" if r["identical"] else "DIFFERENT"
        lines.append(f"| {r['stage']} | {verdict} | {r['difference']:.3g} | {r['note']} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--team-src", required=True, type=Path, help="folder holding cdc/")
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--split", default="validate")
    parser.add_argument("--chunks", nargs="+", metavar="ID")
    parser.add_argument("--dets", required=True, type=Path, help="folder of det files")
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(reproduce.THRESHOLDS))
    parser.add_argument(
        "--rfdetr-checkpoint",
        type=Path,
        help="also run the team's RF-DETR-L .pth in both implementations (needs rfdetr and a GPU)",
    )
    parser.add_argument("--device", help="torch device for --rfdetr-checkpoint")
    args = parser.parse_args(argv)
    ids = args.chunks or [c.chunk_id for c in load(args.release_root, args.split)]
    try:
        results = compare(args.team_src, args.release_root, args.split, ids, args.dets,
                          args.thresholds)  # fmt: skip
    except (OSError, ValueError, KeyError, ImportError) as exc:
        sys.exit(f"error: {exc}")
    if args.rfdetr_checkpoint:
        try:
            team = import_team(args.team_src)
            model = team.train.build_model(args.rfdetr_checkpoint, args.device)
            ours = RfdetrTeamDetector(str(args.rfdetr_checkpoint), device=args.device)
            with tempfile.TemporaryDirectory(prefix="trackan-compare-") as tmp:
                results += stage_models(
                    team, args.release_root, args.split, ids, model, ours, Path(tmp)
                )
        except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
            sys.exit(f"error: {exc}")
    print(format_results(results))
    if not all(r["identical"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
