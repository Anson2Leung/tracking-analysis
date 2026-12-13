"""Where does a frozen tracker lose identities? Counts by kind, on the tuning half only.

    python -m trackan.score.errors --base RUNS/baseline-v1 --name ft23-validate \\
      --release-root ROOT --dets-run RUNS/ft23-validate-e10 --out RUNS/errors/botsort

Reads the baseline's saved tracks (BoT-SORT by default) for every detector and for the oracle
(ground-truth boxes). A split with the role ``holdout`` is analysed on its ``tune`` half; the
holdout chunks are not loaded. Boxes match at IoU 0.5.

* Every fish box not credited by IDF1's identity matching is one of: ``wrong identity`` (a track
  box is on it), ``no track box`` (a detection of confidence 0.3 or more, but no track),
  ``weak detection`` (only 0.1 to 0.3), ``box nearby`` (no detection matches it, but one that
  matches no fish overlaps it at IoU 0.1 or more) or ``nothing there``.
* Every ID switch (CLEAR matching, as scored) is flagged with what happened since the fish was
  last matched. Flags can combine and show what coincides with a switch, not what caused it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackan.data.mot import read_rows
from trackan.data.release import load_release
from trackan.score import baseline
from trackan.score.track import COMBINED

MATCH = 0.5 - np.finfo(float).eps  # as TrackEval compares
LOW, HIGH = 0.1, 0.3  # BoT-SORT's low and high thresholds in the baseline
NEARBY = 0.1  # a detection this close to an undetected fish is a badly placed box
OVERLAPS = (0.1, 0.2, 0.3)

LOST = ("wrong identity", "no track box", "weak detection", "box nearby", "nothing there")
FALSE = ("on a fish, wrong identity", "matching no fish")
FLAGS = (
    "detection gap",
    *(f"overlap {t}" for t in OVERLAPS),
    "annotation gap",
    "old ID on a false box",
    "none",
)
SIZES = {
    "box area": ("under 32x32", "32x32 to 96x96", "over 96x96"),
    "box height / image height": ("under 5%", "5% to 15%", "15% or more"),
}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every ``(x, y, w, h)`` box of ``a`` with every box of ``b``."""
    a, b = a.reshape(-1, 1, 4), b.reshape(1, -1, 4)
    low = np.maximum(a[..., :2], b[..., :2])
    high = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.clip(high - low, 0, None).prod(-1)
    union = a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter
    return inter / np.maximum(union, 1e-12)


def pairs(similarity: np.ndarray) -> list[tuple[int, int]]:
    """One-to-one matches at IoU 0.5: as many as possible, then the highest total IoU."""
    if not similarity.size:
        return []
    score = np.where(similarity >= MATCH, 1000 + similarity, 0)
    rows, cols = linear_sum_assignment(score, maximize=True)
    return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if score[r, c] > 0]


def sizes_of(box: np.ndarray, image_height: int) -> tuple[str, str]:
    area, relative = box[2] * box[3], box[3] / image_height
    by_area = 0 if area < 32**2 else 1 if area <= 96**2 else 2
    by_height = 0 if relative < 0.05 else 1 if relative < 0.15 else 2
    return SIZES["box area"][by_area], SIZES["box height / image height"][by_height]


class Counts:
    """Counts of ``(group, kind)``, overall and by fish size."""

    def __init__(self):
        self.total: Counter = Counter()
        self.by_size: dict[str, Counter] = defaultdict(Counter)

    def add(self, group: str, kind: str, box: np.ndarray, image_height: int) -> None:
        self.total[group, kind] += 1
        for size in sizes_of(box, image_height):
            self.by_size[size][group, kind] += 1

    def as_dict(self) -> dict:
        def nested(counter):
            out: dict = defaultdict(dict)
            for (group, kind), n in counter.items():
                out[group][kind] = n
            return dict(out)

        return {
            "all": nested(self.total),
            "by_size": {size: nested(c) for size, c in self.by_size.items()},
        }


def _frame(rows: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ids, boxes, confidences)`` of MOT ``(id, x, y, w, h, conf)`` rows."""
    table = np.asarray(rows, dtype=float).reshape(-1, 6)
    return table[:, 0].astype(int), table[:, 1:5], table[:, 5]


def analyse_chunk(chunk, tracks: dict, detections: dict | None, counts: Counts) -> None:
    """Add one chunk to ``counts``. ``detections=None`` means ground-truth boxes (oracle)."""
    truth = [_frame([(b.track_id, b.x, b.y, b.w, b.h, 1.0) for b in f.boxes]) for f in chunk.frames]
    found = [_frame(tracks.get(f.number, [])) for f in chunk.frames]
    if detections is None:
        dets = [(boxes, conf) for _, boxes, conf in truth]
    else:
        dets = [_frame(detections.get(f.number, []))[1:] for f in chunk.frames]
    overlaps = [iou(t[1], p[1]) for t, p in zip(truth, found, strict=True)]
    heights = [f.height for f in chunk.frames]

    # IDF1's identity matching: one track id per fish, maximising the frames they agree in
    gt_ids = sorted({int(i) for ids, _, _ in truth for i in ids})
    pred_ids = sorted({int(i) for ids, _, _ in found for i in ids})
    agree = np.zeros((len(gt_ids), len(pred_ids)))
    for (ids, _, _), (pids, _, _), sim in zip(truth, found, overlaps, strict=True):
        for r, c in zip(*np.nonzero(sim >= MATCH), strict=True):
            agree[gt_ids.index(ids[r]), pred_ids.index(pids[c])] += 1
    rows, cols = linear_sum_assignment(agree, maximize=True)
    identity = {gt_ids[r]: pred_ids[c] for r, c in zip(rows, cols, strict=True) if agree[r, c]}

    for n, ((ids, boxes, _), (pids, pboxes, _), sim) in enumerate(
        zip(truth, found, overlaps, strict=True)
    ):
        height = heights[n]
        credited, used = set(), set()
        for r, gid in enumerate(ids):
            for c, pid in enumerate(pids):
                if identity.get(int(gid)) == pid and sim[r, c] >= MATCH and c not in used:
                    credited.add(r)
                    used.add(c)
                    break
        for r in range(len(ids)):
            counts.add("fish", "boxes", boxes[r], height)
            if r in credited:
                counts.add("fish", "identity matched", boxes[r], height)

        lost = [r for r in range(len(ids)) if r not in credited]
        free = [c for c in range(len(pids)) if c not in used]
        kinds = {lost[r]: "wrong identity" for r, _ in pairs(sim[np.ix_(lost, free)])}
        det_boxes, conf = dets[n]
        det_sim = iou(boxes, det_boxes)
        strong = np.nonzero(conf >= HIGH)[0]
        matched = pairs(det_sim[:, strong])
        covered = {r for r, _ in matched}
        rest = [r for r in range(len(ids)) if r not in covered]
        weak = np.nonzero((conf >= LOW) & (conf < HIGH))[0]
        found_weakly = pairs(det_sim[np.ix_(rest, weak)])
        faint = {rest[r] for r, _ in found_weakly}
        taken = {strong[c] for _, c in matched} | {weak[c] for _, c in found_weakly}
        spare = [c for c in np.nonzero(conf >= LOW)[0] if c not in taken]
        near = (det_sim[:, spare] >= NEARBY).any(axis=1)
        for r in lost:
            kind = kinds.get(r) or (
                "no track box"
                if r in covered
                else "weak detection"
                if r in faint
                else "box nearby"
                if near[r]
                else "nothing there"
            )
            counts.add("lost", kind, boxes[r], height)

        on_fish = {c for _, c in pairs(sim)}
        for c in range(len(pids)):
            if c not in used:
                counts.add("false", FALSE[0] if c in on_fish else FALSE[1], pboxes[c], height)

    _switches(truth, found, overlaps, dets, heights, counts)


def _switches(truth, found, overlaps, dets, heights, counts: Counts) -> None:
    """CLEAR matching as TrackEval does it, with flags for every ID switch."""
    last: dict[int, tuple[int, int]] = {}  # fish -> (track id, frame index) last matched
    previous: dict[int, int] = {}  # fish -> track id in the previous frame
    for n, ((ids, boxes, _), (pids, _, _), sim) in enumerate(
        zip(truth, found, overlaps, strict=True)
    ):
        if not len(ids) or not len(pids):
            continue
        keep = np.array([[previous.get(int(g)) == p for p in pids] for g in ids])
        score = 1000 * keep + sim
        score[sim < MATCH] = 0
        rows, cols = linear_sum_assignment(score, maximize=True)
        previous = {}
        for r, c in zip(rows, cols, strict=True):
            if score[r, c] <= 0:
                continue
            fish, track = int(ids[r]), int(pids[c])
            if fish in last and last[fish][0] != track:
                flags = _flags(fish, *last[fish], n, truth, found, dets)
                counts.add("switch", "total", boxes[r], heights[n])
                for flag in flags:
                    counts.add("switch", flag, boxes[r], heights[n])
            previous[fish] = track
            last[fish] = (track, n)


def _flags(fish: int, old: int, since: int, now: int, truth, found, dets) -> list[str]:
    """What happened between frame ``since`` (last match, track ``old``) and the switch."""
    gap = unannotated = false_box = False
    worst = 0.0  # highest overlap of this fish with another
    for n in range(since, now + 1):
        ids, boxes, _ = truth[n]
        here = np.nonzero(ids == fish)[0]
        if not len(here):
            unannotated = True
        else:
            others = np.delete(boxes, here[0], axis=0)
            if len(others):
                worst = max(worst, float(iou(boxes[here[0]], others).max()))
            if since < n < now:
                det_boxes, conf = dets[n]
                near = iou(boxes[here[0]], det_boxes[conf >= LOW])
                gap = gap or not (near >= MATCH).any()
        if n > since:
            pids, pboxes, _ = found[n]
            for box in pboxes[pids == old]:
                false_box = false_box or not (iou(box, boxes) >= MATCH).any()
    flags = ["detection gap"] if gap else []
    flags += [f"overlap {t}" for t in OVERLAPS if worst >= t]
    flags += ["annotation gap"] if unannotated else []
    flags += ["old ID on a false box"] if false_box else []
    # "none" goes by the middle overlap threshold
    if not (gap or unannotated or false_box or worst >= OVERLAPS[1]):
        flags.append("none")
    return flags


def analyse(
    base: Path,
    name: str,
    release_roots: Sequence[str],
    dets_run: Path,
    config: dict,
    label: str = "boxmot_botsort",
) -> dict:
    """``{source: result}`` for every detector and the oracle."""
    folder = base / name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    role = config["splits"][name].get("role", "report")
    if role == "holdout":
        wanted = baseline.halves(manifest["recordings"])["tune"]
    elif role == "tune":
        wanted = sorted(manifest["recordings"])
    else:
        raise ValueError(f"{name} has the role {role!r}; only a tuning half may be analysed")
    sources = [*sorted(manifest["checksums"]), baseline.ORACLE]
    official = {}
    for source in sources:
        path = folder / source / f"{label}.json"
        if not path.is_file():
            raise ValueError(f"no {path}; freeze the split (for oracle: baseline oracle)")
        official[source] = json.loads(path.read_text(encoding="utf-8"))
        if source == baseline.ORACLE:
            continue
        if baseline.checksum(dets_run / source / "dets") != manifest["checksums"][source]:
            raise ValueError(f"{dets_run / source / 'dets'}: not the baseline's detections")
    chunks = load_release(
        list(release_roots),
        split=manifest["split"],
        check=False,
        missing_annotations="skip",
        missing_images="skip",
        chunk_ids=wanted,
    )
    chunks = [c for c in chunks if c.chunk_id in official[sources[0]]]  # the scored ones
    if not chunks:
        raise ValueError("no chunks to analyse")
    results = {}
    for source in sources:
        print(f"=== {source}: {len(chunks)} chunks", flush=True)
        counts = Counts()
        for chunk in chunks:
            file = f"{chunk.chunk_id}.txt"
            tracks = read_rows(folder / source / "tracks" / label / file)
            detections = None
            if source != baseline.ORACLE:
                detections = read_rows(dets_run / source / "dets" / file)
            analyse_chunk(chunk, tracks, detections, counts)
        scored = baseline.subset(official[source], [c.chunk_id for c in chunks])[COMBINED]
        results[source] = {
            "chunks": len(chunks),
            "official": {k: scored[k] for k in ("IDF1", "IDTP", "IDFN", "IDFP", "IDSW")},
            **counts.as_dict(),
        }
    return results


def _share(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.0f}%)" if total else str(n)


def _table(title: str, sources: list[str], rows: list[tuple]) -> list[str]:
    head = ["", f"## {title}", "", "| | " + " | ".join(sources) + " |"]
    head.append("|" + "---|" * (len(sources) + 1))
    return head + [f"| {name} | " + " | ".join(cells) + " |" for name, *cells in rows]


def report(name: str, label: str, results: dict) -> str:
    """Markdown report of :func:`analyse`."""
    sources = list(results)

    def get(source, group, kind, size=None):
        part = results[source]["all"] if size is None else results[source]["by_size"].get(size, {})
        return part.get(group, {}).get(kind, 0)

    def total(source, group, kinds, size=None):
        return sum(get(source, group, k, size) for k in kinds)

    def row(title, value):
        return (title, *(value(s) for s in sources))

    def block(group, kinds, whole, size=None):
        return [row(k, lambda s, k=k: _share(get(s, group, k, size), whole(s))) for k in kinds]

    lines = [
        f"# Errors of {label} on {name}, tuning half",
        "",
        f"{results[sources[0]]['chunks']} chunks. `oracle` is the tracker on ground-truth boxes, "
        "so its errors are the tracker's own.",
    ]
    lines += _table(
        "Detector or tracker limit",
        sources,
        [
            row("IDF1", lambda s: f"{100 * results[s]['official']['IDF1']:.2f}"),
            row("ID switches, official", lambda s: str(results[s]["official"]["IDSW"])),
            row("ID switches, counted here", lambda s: str(get(s, "switch", "total"))),
            row("lost identity matches, official", lambda s: str(results[s]["official"]["IDFN"])),
            row("lost identity matches, counted here", lambda s: str(total(s, "lost", LOST))),
        ],
    )
    lines += _table(
        "Lost identity matches",
        sources,
        block("lost", LOST, lambda s: total(s, "lost", LOST)),
    )
    lines += [
        "",
        "Re-ID can only help with `wrong identity`. Agreed rule: train a fish re-ID model if it "
        "is at least 33% of lost identity matches for either detector.",
    ]
    lines += _table(
        "False track boxes", sources, block("false", FALSE, lambda s: total(s, "false", FALSE))
    )
    lines += _table(
        "ID switches by what coincides (flags can combine)",
        sources,
        block("switch", FLAGS, lambda s: get(s, "switch", "total")),
    )
    for measure, sizes in SIZES.items():
        for size in sizes:
            rows = [
                row("fish boxes", lambda s, z=size: str(get(s, "fish", "boxes", z))),
                row(
                    "identity matched",
                    lambda s, z=size: _share(
                        get(s, "fish", "identity matched", z), get(s, "fish", "boxes", z)
                    ),
                ),
                *block("lost", LOST, lambda s, z=size: total(s, "lost", LOST, z), size),
                *block("false", FALSE, lambda s, z=size: total(s, "false", FALSE, z), size),
                row("ID switches", lambda s, z=size: str(get(s, "switch", "total", z))),
                *block("switch", FLAGS, lambda s, z=size: get(s, "switch", "total", z), size),
            ]
            lines += _table(f"{measure}: {size}", sources, rows)
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=baseline.DEFAULT_CONFIG)
    parser.add_argument("--base", required=True, type=Path, help="frozen baseline folder")
    parser.add_argument("--name", required=True, help="split name in the config")
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--dets-run", required=True, type=Path, help="folder with <detector>/dets")
    parser.add_argument("--tracker", default="boxmot_botsort", help="baseline tracker label")
    parser.add_argument("--out", required=True, type=Path, help="folder for the report")
    args = parser.parse_args(argv)
    try:
        results = analyse(
            args.base,
            args.name,
            args.release_root,
            args.dets_run,
            baseline.load_config(args.config),
            args.tracker,
        )
        baseline.write_json(args.out / "errors.json", results)
        text = report(args.name, args.tracker, results)
        (args.out / "errors.md").write_text(text, encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
    print(text)


if __name__ == "__main__":
    main()
