"""Why do the detectors miss fish? Recall of saved detections under different conditions.

    python -m trackan.score.diagnose --release-root ROOT --split validate \\
      --dets-run RUNS/ft23-validate-e10 --base RUNS/baseline-v1 --name ft23-validate \\
      --out RUNS/diagnose/ft23 [--gallery 40]

Reads the saved detections (``--dets-run/<detector>/dets``, confidence floor 0.05) and the release
and writes ``diagnose.md`` and ``diagnose.json``: aggregate counts only, no per-fish data. With
``--base`` and ``--name`` the baseline's rules apply: a split with a holdout role is analysed on its
tuning half, a ``report`` split is refused (it must stay unseen), and the detections must be the
baseline's. Needs no GPU. The tables answer these questions:

1. Recall by confidence floor and fish size: are the fish found but below the cut-off?
2. Recall by IoU threshold, and size of the best box relative to the label: are boxes misplaced?
3. Recall for hand-labeled and interpolated labels (if ``annotations.json`` has the flag):
   do the interpolated labels drift?
4. Boxes that match no fish, by confidence and size: are they real but unlabeled fish?

``--gallery N`` also saves crops of the N most confident boxes that match no fish and N missed fish
into ``OUT/gallery``. Those are pictures from the images, so use it on FishTrack23 only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackan.data.mot import read_rows
from trackan.data.release import Chunk, load_release
from trackan.score import baseline
from trackan.score.errors import iou, sizes_of

FLOORS = (0.05, 0.1, 0.3, 0.5)  # confidence floors for the recall table
IOUS = (0.1, 0.3, 0.5, 0.75)  # IoU thresholds for the second table
BEST = 0.1  # a box this close to a fish counts as "the box for that fish" for the size ratios
BANDS = ((0.05, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01))
DISTANCES = ("labeled", "1 to 5", "6 to 15", "over 15", "no labeled frame")
SIZE_NAMES = ("under 32x32", "32x32 to 96x96", "over 96x96")
ALLOWED_ROLES = ("holdout", "tune", "check")  # a "report" split stays unseen


def matched_truth(ious: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching at ``tau`` that maximizes matches, then the IoU sum.

    Returns which fish (rows) and which boxes (columns) are matched.
    """
    valid = ious >= tau
    weight = np.where(valid, 1000.0 + ious, 0.0)
    rows, cols = linear_sum_assignment(weight, maximize=True)
    keep = valid[rows, cols]
    truth, boxes = np.zeros(ious.shape[0], bool), np.zeros(ious.shape[1], bool)
    truth[rows[keep]], boxes[cols[keep]] = True, True
    return truth, boxes


def hand_labeled(annotations: Path) -> dict[tuple[str, int], bool] | None:
    """``{(image, track id): interpolated}``, or None when the file has no such flag."""
    if not annotations.is_file():
        return None
    records = json.loads(annotations.read_text(encoding="utf-8"))
    if not any("interpolated" in r for r in records):
        return None
    return {(r["image"], int(r["track_id"])): bool(r.get("interpolated")) for r in records}


def distance_names(chunk: Chunk, flags: dict) -> dict[tuple[int, int], str]:
    """``{(frame number, track id): distance bucket}`` to the nearest hand-labeled frame."""
    frames_by_fish: dict[int, list[int]] = defaultdict(list)
    for frame in chunk.frames:
        for box in frame.boxes:
            if not flags.get((frame.image.name, box.track_id), False):
                frames_by_fish[box.track_id].append(frame.number)
    names = {}
    for frame in chunk.frames:
        for box in frame.boxes:
            known = frames_by_fish.get(box.track_id)
            if not known:
                gap = None
            elif not flags.get((frame.image.name, box.track_id), False):
                gap = 0
            else:
                gap = min(abs(frame.number - n) for n in known)
            names[(frame.number, box.track_id)] = (
                DISTANCES[4] if gap is None else
                DISTANCES[0] if gap == 0 else
                DISTANCES[1] if gap <= 5 else
                DISTANCES[2] if gap <= 15 else
                DISTANCES[3]
            )  # fmt: skip
    return names


class Tally:
    """Counts ``[hits, total]`` per key."""

    def __init__(self):
        self.cells: dict = defaultdict(lambda: [0, 0])

    def add(self, key, hit: bool) -> None:
        cell = self.cells[key]
        cell[0] += bool(hit)
        cell[1] += 1

    def rate(self, key) -> str:
        hits, total = self.cells.get(key, (0, 0))
        return f"{100 * hits / total:.1f}% ({hits}/{total})" if total else "-"


class Diagnosis:
    """Everything counted for one detector."""

    def __init__(self):
        self.recall = Tally()  # (floor, size) at IoU 0.5
        self.precision = Tally()  # (floor, "boxes") matched / all
        self.by_iou = Tally()  # (iou, size) at floor 0.05
        self.ratios: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.label = Tally()  # (floor, "hand" or "interpolated", size) at IoU 0.5
        self.distance = Tally()  # (floor, distance bucket) at IoU 0.5
        self.unmatched = Tally()  # (confidence band, size): unmatched boxes among all boxes
        self.has_flags = False
        self.false_boxes: list[tuple[float, str, int, np.ndarray]] = []
        self.missed: list[tuple[str, int, np.ndarray]] = []


def analyse_chunk(
    chunk: Chunk, dets: dict, flags: dict | None, out: Diagnosis, gallery: int
) -> None:
    """Add one chunk's counts. ``dets`` is ``{frame: [(id, x, y, w, h, conf)]}``."""
    distances = distance_names(chunk, flags) if flags is not None else {}
    out.has_flags = out.has_flags or flags is not None
    for frame in chunk.frames:
        truth = np.array([[b.x, b.y, b.w, b.h] for b in frame.boxes], dtype=float).reshape(-1, 4)
        rows = np.array([r[1:] for r in dets.get(frame.number, [])], dtype=float).reshape(-1, 5)
        boxes, conf = rows[:, :4], rows[:, 4]
        sizes = [sizes_of(t, frame.height)[0] for t in truth]
        overlaps = (
            iou(truth, boxes) if len(truth) and len(boxes) else np.zeros((len(truth), len(boxes)))
        )
        for floor in FLOORS:
            use = conf >= floor
            hit, taken = matched_truth(overlaps[:, use], 0.5)
            for i, size in enumerate(sizes):
                out.recall.add((floor, size), hit[i])
                out.recall.add((floor, "all"), hit[i])
            for matched in taken:
                out.precision.add((floor, "boxes"), matched)
            if floor in (0.05, 0.3) and frame.boxes:
                for i, box in enumerate(frame.boxes):
                    if flags is not None:
                        kind = (
                            "interpolated"
                            if flags.get((frame.image.name, box.track_id))
                            else "hand"
                        )
                        out.label.add((floor, kind, sizes[i]), hit[i])
                        out.label.add((floor, kind, "all"), hit[i])
                        out.distance.add((floor, distances[(frame.number, box.track_id)]), hit[i])
            if floor == 0.3 and gallery:
                for i in np.nonzero(~hit)[0]:
                    out.missed.append((chunk.chunk_id, frame.number, truth[i]))
        for tau in IOUS:
            hit, _ = matched_truth(overlaps, tau)
            for i, size in enumerate(sizes):
                out.by_iou.add((tau, size), hit[i])
                out.by_iou.add((tau, "all"), hit[i])
        for i, size in enumerate(sizes):  # the best box for each fish
            if overlaps.shape[1] and overlaps[i].max() >= BEST:
                best = boxes[int(overlaps[i].argmax())]
                out.ratios[size]["width"].append(best[2] / truth[i][2])
                out.ratios[size]["height"].append(best[3] / truth[i][3])
                out.ratios[size]["iou"].append(float(overlaps[i].max()))
            else:
                out.ratios[size]["no box"].append(1.0)
        _, taken = matched_truth(overlaps, 0.5)
        for j, box in enumerate(boxes):
            band = next((b for b in BANDS if b[0] <= conf[j] < b[1]), None)
            if band is None:
                continue
            size = sizes_of(box, frame.height)[0]
            out.unmatched.add((band, size), not taken[j])
            out.unmatched.add((band, "all"), not taken[j])
            if gallery and not taken[j]:
                out.false_boxes.append((float(conf[j]), chunk.chunk_id, frame.number, box))


def _table(header: Sequence[str], rows: Sequence[Sequence]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


def _median(values: list[float]) -> str:
    return f"{statistics.median(values):.2f}" if values else "-"


def format_report(results: dict[str, Diagnosis], title: str) -> str:
    """Markdown tables, one set per detector."""
    lines = [f"# Detection diagnosis: {title}", ""]
    sizes = ("all", *SIZE_NAMES)
    for name, d in results.items():
        lines += [
            f"## {name}",
            "",
            "### Recall at IoU 0.5 by confidence floor (fish found / fish)",
            "",
        ]
        lines += _table(
            ["floor", "boxes kept that match a fish", *sizes],
            [
                [f, d.precision.rate((f, "boxes")), *(d.recall.rate((f, s)) for s in sizes)]
                for f in FLOORS
            ],
        )
        lines += ["", "### Recall with every box (floor 0.05) by IoU threshold", ""]
        lines += _table(
            ["IoU", *sizes], [[t, *(d.by_iou.rate((t, s)) for s in sizes)] for t in IOUS]
        )
        lines += [
            "",
            f"### Best box for each fish (IoU of {BEST} or more), median ratio to the label",
            "",
        ]
        rows = []
        for size in SIZE_NAMES:
            r = d.ratios.get(size, {})
            fish = len(r.get("iou", [])) + len(r.get("no box", []))
            rows.append(
                [size, fish, _median(r.get("width", [])), _median(r.get("height", [])),
                 _median(r.get("iou", [])), len(r.get("no box", []))]
            )  # fmt: skip
        lines += _table(["fish size", "fish", "width", "height", "IoU", "no box at all"], rows)
        lines += ["", "### Hand-labeled against interpolated labels (recall at IoU 0.5)", ""]
        if not d.has_flags:
            lines.append("No `interpolated` flag in this split's annotations.")
        else:
            rows = [
                [f, kind, *(d.label.rate((f, kind, s)) for s in sizes)]
                for f in (0.05, 0.3)
                for kind in ("hand", "interpolated")
            ]
            lines += _table(["floor", "labels", *sizes], rows)
            lines += ["", "By frames to the nearest hand-labeled frame of the same fish:", ""]
            rows = [[f, *(d.distance.rate((f, k)) for k in DISTANCES)] for f in (0.05, 0.3)]
            lines += _table(["floor", *DISTANCES], rows)
        lines += ["", "### Boxes that match no fish (IoU 0.5), by confidence and size", ""]
        rows = [
            [f"{lo} to {min(hi, 1.0)}", *(d.unmatched.rate(((lo, hi), s)) for s in sizes)]
            for lo, hi in BANDS
        ]
        lines += _table(["confidence", *sizes], rows) + [""]
    return "\n".join(lines) + "\n"


def save_gallery(folder: Path, chunks: dict[str, Chunk], diagnosis: Diagnosis, count: int) -> None:
    """Crops (with margin) of the most confident false boxes and of missed fish."""
    from PIL import Image  # noqa: PLC0415  (only needed here)

    frames = {(c.chunk_id, f.number): f for c in chunks.values() for f in c.frames}
    picks = {
        "false_boxes": [
            (cid, n, box, f"conf{conf:.2f}")
            for conf, cid, n, box in sorted(diagnosis.false_boxes, key=lambda t: -t[0])[:count]
        ],
        "missed_fish": [
            (cid, n, box, "missed")
            for cid, n, box in diagnosis.missed[:: max(1, len(diagnosis.missed) // count)][:count]
        ],
    }
    for kind, items in picks.items():
        (folder / kind).mkdir(parents=True, exist_ok=True)
        for i, (cid, number, box, note) in enumerate(items):
            frame = frames[(cid, number)]
            x, y, w, h = box
            pad = max(w, h)
            region = (
                max(0, int(x - pad)),
                max(0, int(y - pad)),
                min(frame.width, int(x + w + pad)),
                min(frame.height, int(y + h + pad)),
            )
            with Image.open(frame.image) as image:
                crop = image.convert("RGB").crop(region)
            scale = max(1, 160 // max(crop.size))
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.BICUBIC)
            crop.save(folder / kind / f"{i:03d}_{cid}_{number}_{note}.png")


def analyse(
    roots: Sequence[str], split: str, dets_run: Path, detectors: Sequence[str],
    only: Sequence[str] | None, gallery: int,
) -> tuple[dict[str, Diagnosis], dict[str, Chunk]]:  # fmt: skip
    """The diagnosis of every detector over the chunks of the split (or ``only`` those)."""
    chunks = {
        c.chunk_id: c
        for c in load_release(
            list(roots), split=split, check=False, missing_annotations="skip", missing_images="skip"
        )
        if only is None or c.chunk_id in only
    }
    if not chunks:
        raise ValueError(f"no chunks to analyse in split {split!r}")
    folders = {}
    for root in roots:
        manifest = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["chunks"]:
            if entry["chunk_id"] in chunks:
                folders[entry["chunk_id"]] = Path(root) / entry["path"]
    flags = {cid: hand_labeled(folders[cid] / "annotations.json") for cid in chunks}
    results = {}
    for detector in detectors:
        diagnosis = results[detector] = Diagnosis()
        for cid, chunk in sorted(chunks.items()):
            path = dets_run / detector / "dets" / f"{cid}.txt"
            if not path.is_file():
                raise ValueError(f"missing detections {path}")
            analyse_chunk(chunk, read_rows(path), flags[cid], diagnosis, gallery)
    return results, chunks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--split", help="release split (default: the baseline's split)")
    parser.add_argument("--dets-run", required=True, type=Path, help="folder with <detector>/dets")
    parser.add_argument("--detectors", nargs="+", help="default: those of the baseline")
    parser.add_argument("--base", type=Path, help="frozen baseline folder (applies its rules)")
    parser.add_argument("--name", help="split name in the baseline (with --base)")
    parser.add_argument("--config", type=Path, default=baseline.DEFAULT_CONFIG)
    parser.add_argument("--gallery", type=int, default=0, help="save N crops of each kind")
    parser.add_argument("--out", required=True, type=Path, help="folder for the report")
    args = parser.parse_args(argv)
    try:
        only, split, detectors, title = None, args.split, args.detectors, args.dets_run.name
        if args.base:
            if not args.name:
                raise ValueError("--base needs --name")
            config = baseline.load_config(args.config)
            role = config["splits"][args.name].get("role", "report")
            if role not in ALLOWED_ROLES:
                raise ValueError(f"{args.name} has the role {role!r}; it must stay unseen")
            manifest = json.loads((args.base / args.name / "manifest.json").read_text("utf-8"))
            split = split or manifest["split"]
            detectors = detectors or sorted(manifest["checksums"])
            for detector in detectors:
                if (
                    baseline.checksum(args.dets_run / detector / "dets")
                    != manifest["checksums"][detector]
                ):
                    raise ValueError(f"{detector}: not the baseline's detections")
            only = manifest.get("chunks")  # a baseline may hold only some chunks of its split
            if role == "holdout":
                only = baseline.halves(manifest["recordings"])["tune"]
            title = f"{args.name}" + (" (tuning half)" if only else "")
        if not (split and detectors):
            raise ValueError("give --split and --detectors, or --base and --name")
        results, chunks = analyse(
            args.release_root, split, args.dets_run, detectors, only, args.gallery
        )
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"error: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    text = format_report(results, f"{title}, {len(chunks)} chunks")
    (args.out / "diagnose.md").write_text(text, encoding="utf-8")
    summary = {
        name: {"recall": {f"{k[0]}|{k[1]}": v for k, v in d.recall.cells.items()}}
        for name, d in results.items()
    }
    (args.out / "diagnose.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if args.gallery:
        for name, d in results.items():
            save_gallery(args.out / "gallery" / name, chunks, d, args.gallery)
    print(text)


if __name__ == "__main__":
    main()
