"""Run the team's tracker on saved detections and score the result as the team does.

    python -m trackan.score.reproduce --release-root ROOT --split validate --chunks 0306 0507 \\
      --dets RUNS/team/rfdetr_l_heldout/dets --out RUNS/reproduce/rfdetr_l_heldout \\
      --published 0.943 0.989 --at 0.65

``--dets`` holds one det file per chunk, written by ``trackan.track.write_detections`` with
``--detector rfdetr_team`` (or ``yolo26``). For every ByteTrack activation threshold (0.30 to 0.70
by default, as the team sweeps) the detections go through ``trackan.track.team_bytetrack``, and the
tracked boxes are scored the way ``cdc.submit.score_day.score_tracking`` does: detection F1 from the
tracked boxes (mean over IoU 0.50 to 0.85) and pooled IDF1 at 0.5. Both come from the team's scorer
(``trackan.score.doc04_reference``) and from ours, side by side. With ``--published DET_F1 IDF1``
and ``--at THRESHOLD`` the row at that threshold is compared with the team's published numbers.
``--fill-gaps`` interpolates the frames missing inside a track, as the team's ``fill_gaps`` does.
Needs no GPU. The report holds aggregate numbers only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trackan.data.mot import read_rows
from trackan.score import detect
from trackan.score.crosscheck import _sd, load, reference_detection, reference_identity
from trackan.score.doc04_reference import f1
from trackan.score.track import COMBINED, score
from trackan.track import run_tracker
from trackan.track.run_tracker import write_tracker

THRESHOLDS = tuple(round(0.30 + 0.05 * k, 2) for k in range(9))  # the team's sweep, 0.30 to 0.70
TOLERANCE = 0.002  # how far from a published number counts as reproduced


def fill_gaps(rows: Sequence[tuple]) -> list[tuple]:
    """Rows ``(frame, id, x, y, w, h, conf)`` with each missing frame inside a track interpolated.

    Same as ``cdc.track.perframe.fill_gaps``: linear in the four box numbers, track ends kept.
    """
    by_track: dict[int, list[tuple]] = defaultdict(list)
    for row in rows:
        by_track[row[1]].append(row)
    out = list(rows)
    for track, mine in by_track.items():
        mine.sort(key=lambda r: r[0])
        have = np.array([r[0] for r in mine], dtype=float)
        for frame in sorted(set(range(int(have[0]), int(have[-1]) + 1)) - set(have.astype(int))):
            box = [float(np.interp(frame, have, [r[k] for r in mine])) for k in range(2, 6)]
            out.append((frame, track, *box, 1.0))
    return sorted(out, key=lambda r: (r[0], r[1]))


def fill_folder(folder: Path) -> None:
    """Fill the gaps of every track file of ``folder`` in place."""
    for path in sorted(folder.glob("*.txt")):
        rows = [
            (frame, tid, x, y, w, h, conf)
            for frame, items in read_rows(path).items()
            for tid, x, y, w, h, conf in items
        ]
        write_tracker(path, fill_gaps(rows))


def team_score(chunks: list, folder: Path) -> tuple[float, float]:
    """Detection F1 of the tracked boxes and pooled IDF1, from the team's scorer."""
    counts = np.zeros((len(detect.THRESHOLDS), 3), dtype=np.int64)
    pooled = np.zeros(3, dtype=np.int64)
    for chunk in chunks:
        tracks = read_rows(folder / f"{chunk.chunk_id}.txt")
        counts += reference_detection(chunk, tracks, 0.0)
        pooled += reference_identity(chunk, tracks)
    return _sd(counts), f1(*pooled.tolist())


def our_score(roots: Sequence[str], split: str, ids: Sequence[str], folder: Path) -> tuple:
    """Detection F1 of the tracked boxes and pooled IDF1, from our scorers."""
    frames = detect.load_sequences(roots, split, folder, chunk_ids=ids)
    counts = sum(detect.sweep_counts(f, detect.THRESHOLDS, [0.0])[0] for f in frames.values())
    return _sd(counts), score(folder, split, release_roots=list(roots), chunk_ids=ids)[COMBINED][
        "IDF1"
    ]


def sweep(
    roots: Sequence[str],
    split: str,
    ids: Sequence[str],
    dets: Path,
    out: Path,
    thresholds: Sequence[float] = THRESHOLDS,
    fill: bool = False,
) -> list[dict]:
    """Track at every threshold and score; one row per threshold."""
    chunks = load(roots, split, ids)
    rows = []
    for threshold in thresholds:
        folder = out / "tracks" / f"{threshold:.2f}"
        run_tracker.main(
            ["--release-root", *roots, "--split", split, "--detections", str(dets),
             "--tracker", "trackan.track.team_bytetrack:factory",
             "--tracker-param", f"threshold={threshold}",
             "--chunks", *ids, "--out", str(folder), "--overwrite"]
        )  # fmt: skip
        if fill:
            fill_folder(folder)
        det_team, idf1_team = team_score(chunks, folder)
        det_ours, idf1_ours = our_score(roots, split, ids, folder)
        rows.append(
            {
                "threshold": threshold,
                "det_f1_team": det_team,
                "idf1_team": idf1_team,
                "det_f1_ours": det_ours,
                "idf1_ours": idf1_ours,
            }
        )
    return rows


def format_report(rows: list[dict], title: str, published: tuple | None, at: float | None) -> str:
    """Markdown table of the sweep, and the comparison with the published numbers."""
    lines = [
        f"# Reproduction: {title}",
        "",
        "Detection F1 is of the tracked boxes (mean over IoU 0.50 to 0.85), IDF1 pooled at 0.5.",
        "",
        "| threshold | det F1 (team scorer) | IDF1 (team scorer) | det F1 (ours) | IDF1 (ours) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['threshold']:.2f} | {r['det_f1_team']:.4f} | {r['idf1_team']:.4f} | "
            f"{r['det_f1_ours']:.4f} | {r['idf1_ours']:.4f} |"
        )
    if published and at is not None:
        row = next((r for r in rows if abs(r["threshold"] - at) < 1e-9), None)
        if row is None:
            lines += ["", f"No row at threshold {at}."]
        else:
            lines += ["", f"## Against the team's published numbers (threshold {at:.2f})", ""]
            lines += ["| | published | team scorer | difference |", "|---|---|---|---|"]
            ok = True
            for name, want, got in (
                ("det F1", published[0], row["det_f1_team"]),
                ("IDF1", published[1], row["idf1_team"]),
            ):
                ok &= abs(got - want) <= TOLERANCE
                lines.append(f"| {name} | {want:.4f} | {got:.4f} | {got - want:+.4f} |")
            verdict = "reproduced" if ok else "NOT reproduced"
            lines += ["", f"**{verdict}** (tolerance {TOLERANCE}).", ""]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--split", default="validate")
    parser.add_argument("--chunks", nargs="+", required=True, metavar="ID")
    parser.add_argument("--dets", required=True, type=Path, help="folder of det files")
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    parser.add_argument("--fill-gaps", action="store_true", help="interpolate gaps inside tracks")
    parser.add_argument("--published", nargs=2, type=float, metavar=("DET_F1", "IDF1"))
    parser.add_argument("--at", type=float, help="threshold the published numbers belong to")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        rows = sweep(
            args.release_root, args.split, args.chunks, args.dets, args.out,
            args.thresholds, args.fill_gaps,
        )  # fmt: skip
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"error: {exc}")
    title = f"{args.dets} on {' '.join(args.chunks)}" + (", gaps filled" if args.fill_gaps else "")
    text = format_report(rows, title, args.published, args.at)
    (args.out / "reproduce.md").write_text(text, encoding="utf-8")
    (args.out / "reproduce.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
