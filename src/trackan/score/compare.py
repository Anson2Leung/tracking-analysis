"""Is a new tracker better than the frozen baselines? Same detections, same scoring.

    python -m trackan.score.compare --base RUNS/baseline-v1 --name comp-extra \\
      --release-root ROOT --dets-run RUNS/comp-extra-e10 \\
      --tracker my.module:factory --out RUNS/compare/mine-extra

The new tracker is also run on ground-truth boxes and compared with the baseline trackers on the
same boxes (the ``oracle`` sections), so the baseline needs its oracle results.

The detections must match the baseline's checksum. By default the new tracker only sees boxes
with confidence at or above the baseline cut-off (0.3); ``--no-score-filter`` hands it everything,
for trackers that use low-score boxes themselves. Differences in pooled IDF1 get a 95% interval
from resampling whole recordings, both trackers on the same resample.

A split with the role ``holdout`` is reported in two halves by recording: tune your tracker on
``tune``; only ``holdout`` gives a verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trackan.data.mot import read_rows, write_detections
from trackan.score import baseline
from trackan.score.track import COMBINED

MIN_RECORDINGS = 10  # fewer than this and an interval says too little to give a verdict
RESAMPLES = 2000


def filter_detections(source: Path, out_dir: Path, cut: float) -> Path:
    """Copy det files, keeping boxes with confidence at least ``cut``."""
    for path in sorted(source.glob("*.txt")):
        rows = [
            (frame, x, y, w, h, conf)
            for frame, items in read_rows(path).items()
            for _, x, y, w, h, conf in items
            if conf >= cut
        ]
        write_detections(out_dir / path.name, rows)
    return out_dir


def _idf1(counts: np.ndarray) -> np.ndarray:
    """IDF1 from ``[..., (IDTP, IDFN, IDFP)]``."""
    tp, fn, fp = counts[..., 0], counts[..., 1], counts[..., 2]
    denominator = 2 * tp + fn + fp
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def compare_scores(
    new: dict,
    old: dict,
    recordings: dict[str, str],
    resamples: int = RESAMPLES,
    seed: int = 0,
    min_recordings: int = MIN_RECORDINGS,
) -> dict:
    """Paired comparison of two ``score()`` results over the same chunks."""
    chunks = sorted(set(old) - {COMBINED})
    if sorted(set(new) - {COMBINED}) != chunks:
        raise ValueError("the two runs do not cover the same chunks")
    groups = sorted({recordings[c] for c in chunks})
    index = np.array([groups.index(recordings[c]) for c in chunks])

    def per_group(values: np.ndarray) -> np.ndarray:
        total = np.zeros((len(groups), values.shape[1]))
        np.add.at(total, index, values)
        return total

    def counts(scores):
        return np.array([[scores[c][k] for k in ("IDTP", "IDFN", "IDFP")] for c in chunks], float)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), (resamples, len(groups)))
    new_counts, old_counts = per_group(counts(new)), per_group(counts(old))
    differences = _idf1(new_counts[draws].sum(1)) - _idf1(old_counts[draws].sum(1))

    def interval(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)

    result = {
        "chunks": len(chunks),
        "recordings": len(groups),
        "IDF1": new[COMBINED]["IDF1"],
        "baseline_IDF1": old[COMBINED]["IDF1"],
        "IDF1_diff": new[COMBINED]["IDF1"] - old[COMBINED]["IDF1"],
        "IDF1_interval": interval(differences),
        "IDSW_diff": new[COMBINED]["IDSW"] - old[COMBINED]["IDSW"],
    }
    sizes = per_group(np.ones((len(chunks), 1)))[:, 0]
    for metric in ("HOTA", "MOTA"):
        delta = np.array([new[c][metric] - old[c][metric] for c in chunks])
        sums = per_group(delta[:, None])[:, 0]
        pooled = new[COMBINED][metric], old[COMBINED][metric]
        result[f"{metric}_diff"] = None if None in pooled else pooled[0] - pooled[1]
        result[f"{metric}_chunk_mean_diff"] = float(delta.mean())
        result[f"{metric}_chunk_interval"] = interval(sums[draws].sum(1) / sizes[draws].sum(1))
    per_chunk = {c: new[c]["IDF1"] - old[c]["IDF1"] for c in chunks}
    result["better"] = sum(d > 1e-9 for d in per_chunk.values())
    result["worse"] = sum(d < -1e-9 for d in per_chunk.values())
    result["same"] = len(chunks) - result["better"] - result["worse"]
    result["largest_losses"] = sorted(
        ((c, d) for c, d in per_chunk.items() if d < -1e-9), key=lambda item: item[1]
    )[:5]
    low, high = result["IDF1_interval"]
    if len(groups) < min_recordings:
        result["verdict"] = "too few recordings"
    elif low > 0:
        result["verdict"] = "better"
    elif high < 0:
        result["verdict"] = "worse"
    else:
        result["verdict"] = "no clear difference"
    return result


def _points(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:+.2f}"


def report(name: str, role: str, tracker: str, filtered: str, results: dict) -> str:
    """Markdown report of ``{detector: {baseline tracker: compare_scores result}}``."""
    lines = [
        f"# {tracker} against the baseline on {name}",
        "",
        f"Detections given to the new tracker: {filtered}. Differences are new minus baseline, "
        "in percentage points. IDF1 is pooled; its 95% interval resamples recordings. HOTA and "
        "MOTA intervals are for the mean per-chunk difference, not the pooled number. "
        "The `oracle` sections use ground-truth boxes for both.",
    ]
    if role == "tune":
        lines += ["", "**This is the tuning split.** A gain seen only here is unproven."]
    if role == "holdout":
        lines += [
            "",
            "Tune on the `tune` half. Only `holdout` gives a verdict, and each further change made "
            "after reading it weakens that verdict.",
        ]
    for detector, comparisons in results.items():
        first = next(iter(comparisons.values()))
        lines += [
            "",
            f"## {detector} ({first['chunks']} chunks, {first['recordings']} recordings)",
            "",
            f"New tracker: IDF1 {first['IDF1'] * 100:.2f}",
            "",
            "| baseline | its IDF1 | IDF1 diff [95%] | verdict | HOTA diff | per chunk [95%] "
            "| MOTA diff | per chunk [95%] | IDSW diff | chunks better / worse / same |",
            "|" + "---|" * 10,
        ]
        for label, r in comparisons.items():

            def span(pair):
                return f"[{_points(pair[0])}, {_points(pair[1])}]"

            lines.append(
                f"| {label} | {r['baseline_IDF1'] * 100:.2f} | {_points(r['IDF1_diff'])} "
                f"{span(r['IDF1_interval'])} | **{r['verdict']}** | {_points(r['HOTA_diff'])} "
                f"| {_points(r['HOTA_chunk_mean_diff'])} {span(r['HOTA_chunk_interval'])} "
                f"| {_points(r['MOTA_diff'])} "
                f"| {_points(r['MOTA_chunk_mean_diff'])} {span(r['MOTA_chunk_interval'])} "
                f"| {r['IDSW_diff']:+d} | {r['better']} / {r['worse']} / {r['same']} |"
            )
        for label, r in comparisons.items():
            if r["largest_losses"]:
                worst = ", ".join(f"{c} ({_points(d)})" for c, d in r["largest_losses"])
                lines += ["", f"Largest IDF1 losses against {label}: {worst}"]
    return "\n".join(lines) + "\n"


def compare(args: argparse.Namespace) -> str:
    """Run the new tracker on the baseline's detections and compare; returns the report."""
    folder = args.base / args.name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = baseline.load_config(args.config)
    role = config["splits"][args.name].get("role", "report")
    if args.half and role != "holdout":
        raise ValueError(f"--half needs a split with two halves; {args.name} has the role {role}")
    cut = None if args.no_score_filter else config["score_cut"]
    extra = [item for value in args.tracker_param for item in ("--tracker-param", value)]
    chosen = [d for d in manifest["checksums"] if not args.detectors or d in args.detectors]
    if not chosen and baseline.ORACLE not in args.detectors:
        raise ValueError(f"no such detector; the baseline has {', '.join(manifest['checksums'])}")
    for label in manifest["trackers"]:
        if not (folder / baseline.ORACLE / f"{label}.json").is_file():
            raise ValueError(
                f"the oracle baseline is missing; run: python -m trackan.score.baseline oracle "
                f"--name {args.name} --release-root {' '.join(args.release_root)} "
                f"--base {args.base}"
            )
    results = {}
    for detector in [*chosen, baseline.ORACLE]:
        dets = None  # the oracle: ground-truth boxes
        if detector != baseline.ORACLE:
            dets = args.dets_run / detector / "dets"
            if baseline.checksum(dets) != manifest["checksums"][detector]:
                raise ValueError(f"{dets} are not the baseline's detections (checksum differs)")
            if cut is not None:
                dets = filter_detections(dets, args.out / detector / "dets", cut)
        new = baseline.track_and_score(
            args.release_root,
            manifest["split"],
            dets,
            args.tracker,
            extra,
            args.out / detector / "tracks",
            manifest.get("chunks"),
        )
        baseline.write_json(args.out / detector / "scores.json", new)
        if role == "holdout":
            parts = baseline.halves(manifest["recordings"])
            if args.half:  # the other half stays unread
                parts = {args.half: parts[args.half]}
        else:
            parts = {None: None}
        for label in manifest["trackers"]:
            path = folder / detector / f"{label}.json"
            if not path.is_file():
                raise ValueError(f"the baseline is incomplete: no {path}")
            old = json.loads(path.read_text(encoding="utf-8"))
            for half, chunks in parts.items():
                if half is None:
                    key, pair = detector, (new, old)
                else:
                    key = f"{detector}, {half}"
                    pair = baseline.subset(new, chunks), baseline.subset(old, chunks)
                result = compare_scores(*pair, manifest["recordings"])
                if half == "tune":
                    result["verdict"] = "development only"
                if half == "holdout":
                    result["largest_losses"] = []  # chunk names would invite tuning on them
                results.setdefault(key, {})[label] = result
    filtered = "all boxes" if cut is None else f"confidence at least {cut}"
    name = f"{args.tracker} {' '.join(args.tracker_param)}".strip()
    results = dict(sorted(results.items(), key=lambda item: item[0].endswith(", tune")))
    text = report(args.name, role, name, filtered, results)
    text += f"\nBaseline commit `{manifest['commit']}`; new run commit `{baseline.commit()}`.\n"
    baseline.write_json(args.out / "comparison.json", results)
    (args.out / "comparison.md").write_text(text, encoding="utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=baseline.DEFAULT_CONFIG)
    parser.add_argument("--base", required=True, type=Path, help="frozen baseline folder")
    parser.add_argument("--name", required=True, help="split name in the config")
    parser.add_argument("--release-root", nargs="+", required=True)
    parser.add_argument("--dets-run", required=True, type=Path, help="folder with <detector>/dets")
    parser.add_argument("--tracker", required=True, help="e.g. my.module:factory")
    parser.add_argument("--tracker-param", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--detectors", nargs="+", default=[], help="only these detectors (oracle always runs)"
    )
    parser.add_argument("--no-score-filter", action="store_true", help="give it every box")
    parser.add_argument(
        "--half", choices=("tune", "holdout"), help="report only this half of a holdout split"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(compare(args))
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
