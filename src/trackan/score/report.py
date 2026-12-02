"""Combined evaluation report: detection and tracking scores for every detector x tracker.

Reads the output folder of ``run_tracking_test.slurm``::

    OUT_DIR/<detector>/detection_score.json      from trackan.score.detect
    OUT_DIR/<detector>/dets/_timing.json         from trackan.track.write_detections
    OUT_DIR/<detector>/scores/<tracker>.json     from trackan.score.track
    OUT_DIR/oracle/scores/iou.json               ground-truth boxes, the upper bound

and writes ``report.md`` plus CSV files (``detection.csv``, ``tracking.csv``,
``per_sequence.csv``) next to it, or into ``--out``. ``--plots`` adds PNG charts. The best
value of every column is **bold** among the detector rows (the oracle is shown for reference).

    uv run python -m trackan.score.report runs/eval --plots
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trackan.score.detect import bootstrap_sd
from trackan.score.track import COMBINED, COUNT_FIELDS, METRIC_FIELDS

ORACLE = "oracle"
# Lower is better for these; every other metric is higher-is-better.
LOWER_IS_BETTER = frozenset({"IDSW", "Frag", "ML", "MLR", "CLR_FP", "CLR_FN", "IDFN", "IDFP"})
TRACKING_GROUPS = {
    # CDC Document 04 scores tracking with IDF1 at IoU 0.50 from counts pooled over all
    # sequences (the COMBINED row), so it leads; HOTA stays for comparison with the literature.
    "Headline (pooled IDF1)": ("IDF1", "IDSW", "HOTA", "AssA", "DetA", "MOTA"),
    "HOTA family": ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"),
    "CLEAR (MOT accuracy)": (
        "MOTA", "MOTP", "MODA", "sMOTA", "CLR_Re", "CLR_Pr", "CLR_F1", "MT", "PT", "ML", "Frag",
        "IDSW",
    ),
    "Identity": ("IDF1", "IDP", "IDR", "IDTP", "IDFN", "IDFP"),
    "Counts": ("Dets", "GT_Dets", "IDs", "GT_IDs", "CLR_TP", "CLR_FP", "CLR_FN"),
}  # fmt: skip
ALL_FIELDS = tuple(f for fields in METRIC_FIELDS.values() for f in fields)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_results(out_dir: str | Path) -> dict[str, dict]:
    """``{detector: {"detection": ..., "timing": ..., "trackers": {name: scores}}}``."""
    out_dir = Path(out_dir)
    results: dict[str, dict] = {}
    for folder in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        score_files = sorted((folder / "scores").glob("*.json"))
        detection = _read_json(folder / "detection_score.json")
        if not score_files and detection is None:
            continue
        results[folder.name] = {
            "detection": detection,
            "timing": _read_json(folder / "dets" / "_timing.json"),
            "trackers": {f.stem: _read_json(f) for f in score_files if _read_json(f)},
        }
    if not results:
        raise ValueError(f"{out_dir}: no <detector>/scores or detection_score.json found")
    return results


def fmt(field: str, value) -> str:
    """Counts as integers with separators, other metrics as percent."""
    if value is None:
        return "-"
    if field in COUNT_FIELDS:
        return f"{int(value):,}"
    return f"{value * 100:.2f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A GitHub-flavoured Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _bold_best(rows: list[list[str]], raw: list[list[float | None]], lower: list[bool]) -> None:
    """Bold, in place, the best cell of every column (ties all bold). ``rows`` start with labels."""
    for col in range(len(lower)):
        values = [r[col] for r in raw if r[col] is not None]
        if not values:
            continue
        target = min(values) if lower[col] else max(values)
        for row_cells, row_raw in zip(rows, raw, strict=True):
            if row_raw[col] == target and len(values) > 1:
                row_cells[col + 1] = f"**{row_cells[col + 1]}**"


def _pairs(results: dict) -> list[tuple[str, str, dict]]:
    """``(detector, tracker, scores)`` with real detectors first and the oracle last."""
    pairs = [
        (det, trk, scores)
        for det, entry in results.items()
        for trk, scores in entry["trackers"].items()
    ]
    return sorted(pairs, key=lambda p: (p[0] == ORACLE, p[0], p[1]))


def detection_section(results: dict) -> tuple[str, list[dict]]:
    """Markdown table and CSV rows for the detection score."""
    rows_md, raw, csv_rows, lower = [], [], [], []
    thresholds: list[str] = []
    for entry in results.values():
        if entry["detection"]:
            thresholds = list(entry["detection"]["thresholds"])
            break
    headers = ["detector", "SD", "conf", "best SD", "best conf", "FPS"] + [
        f"F1@{t}" for t in thresholds
    ]
    for det, entry in results.items():
        d = entry["detection"]
        if not d:
            continue
        sweep = d.get("sweep", {})
        fps = (entry["timing"] or {}).get("fps")
        cells = [
            d["SD"],
            None,
            sweep.get("best_SD"),
            None,
            fps,
            *[d["thresholds"][t]["F1"] for t in thresholds],
        ]
        shown = [
            f"{d['SD']:.4f}",
            f"{d['conf']}" + (" frozen" if d.get("conf_from") else ""),
            f"{sweep['best_SD']:.4f}" if sweep else "-",
            f"{sweep['best_conf']}" if sweep else "-",
            f"{fps:.1f}" if fps else "-",
            *[f"{d['thresholds'][t]['F1']:.4f}" for t in thresholds],
        ]
        rows_md.append([det, *shown])
        raw.append(cells)
        csv_rows.append(dict(zip(headers, [det, *shown], strict=True)))
    if not rows_md:
        return "_No detection scores found._", []
    lower = [False] * (len(headers) - 1)
    _bold_best(rows_md, raw, lower)
    return markdown_table(headers, rows_md), csv_rows


def tracking_sections(results: dict) -> tuple[str, list[dict], list[dict]]:
    """Markdown tables per metric group, combined CSV rows and per-sequence CSV rows."""
    pairs = _pairs(results)
    if not pairs:
        return "_No tracking scores found._", [], []
    parts = []
    for title, fields in TRACKING_GROUPS.items():
        headers = ["detector / tracker", *fields]
        rows, raw = [], []
        for det, trk, scores in pairs:
            combined = scores.get(COMBINED, {})
            rows.append([f"{det} / {trk}", *[fmt(f, combined.get(f)) for f in fields]])
            raw.append([None if det == ORACLE else combined.get(f) for f in fields])
        lower = [f in LOWER_IS_BETTER for f in fields]
        if title != "Counts":
            _bold_best(rows, raw, lower)
        parts.append(f"### {title}\n\n" + markdown_table(headers, rows))
    combined_rows, sequence_rows = [], []
    for det, trk, scores in pairs:
        for name, values in scores.items():
            record = {"detector": det, "tracker": trk, **{f: values.get(f) for f in ALL_FIELDS}}
            if name == COMBINED:
                combined_rows.append(record)
            else:
                sequence_rows.append({**record, "sequence": name})
    return "\n\n".join(parts), combined_rows, sequence_rows


INTERVAL_METRICS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1")


def bootstrap_mean_interval(values: Sequence[float], resamples: int, seed: int = 0):
    """Mean and 95% percentile interval of ``values`` resampled with replacement."""
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [data[rng.integers(0, len(data), len(data))].mean() for _ in range(resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(data.mean()), float(low), float(high)


def interval_section(results: dict, resamples: int) -> str:
    """Bootstrap intervals over chunks, for the detection score and the per-sequence tracking
    metrics. Few chunks make the scores noisy, so this shows how much to trust a difference."""
    parts = [
        f"Bootstrap over chunks ({resamples} resamples, 95% interval). Detection SD pools "
        "counts like the score itself; tracking values are means of per-sequence scores "
        "(a macro average, so they differ from the pooled COMBINED numbers above)."
    ]
    rows = []
    for det, entry in results.items():
        d = entry["detection"]
        if d and d.get("per_sequence"):
            low, high = bootstrap_sd(d["per_sequence"], resamples)
            rows.append(
                [det, f"{d['SD']:.4f}", f"[{low:.4f}, {high:.4f}]", str(len(d["per_sequence"]))]
            )
    if rows:
        parts.append(
            "### Detection SD\n\n"
            + markdown_table(["detector", "SD", "95% interval", "chunks"], rows)
        )
    rows = []
    for det, trk, scores in _pairs(results):
        sequences = [v for name, v in scores.items() if name != COMBINED]
        if len(sequences) < 2:
            continue
        cells = []
        for metric in INTERVAL_METRICS:
            mean, low, high = bootstrap_mean_interval(
                [s[metric] for s in sequences if metric in s], resamples
            )
            cells.append(f"{mean * 100:.1f} [{low * 100:.1f}, {high * 100:.1f}]")
        rows.append([f"{det} / {trk}", str(len(sequences)), *cells])
    if rows:
        parts.append(
            "### Tracking (mean over sequences)\n\n"
            + markdown_table(["detector / tracker", "sequences", *INTERVAL_METRICS], rows)
        )
    return "\n\n".join(parts) if len(parts) > 1 else ""


def build_report(
    results: dict, bootstrap: int = 0, run_info: str | None = None
) -> tuple[str, dict[str, list[dict]]]:
    """The Markdown report and the rows of the CSV files.

    ``run_info`` (which job and settings produced the report) is shown under the title.
    """
    detection_md, detection_rows = detection_section(results)
    tracking_md, combined_rows, sequence_rows = tracking_sections(results)
    intervals = interval_section(results, bootstrap) if bootstrap else ""
    text = "\n\n".join(
        [
            "# Evaluation report",
            *([f"Run: {run_info}"] if run_info else []),
            "Percent values except counts (IDSW, Frag, MT, PT, ML, TP/FP/FN and the like). "
            "**Bold** marks the best detector/tracker pair in each column "
            "(the oracle, which tracks ground-truth boxes, is a reference only).",
            "## Detection\n\nSD is the mean F1 over the IoU thresholds shown (`F1@<IoU>`) at "
            "confidence cut-off `conf`; `best SD` is the best cut-off on a validation grid, "
            "an upper bound because that cut-off is chosen on the data it is scored on "
            "(a `conf` frozen from another split is marked `frozen`). "
            "FPS is detector speed on the evaluation machine.\n\n" + detection_md,
            "## Tracking\n\n" + tracking_md,
            *(["## Confidence intervals\n\n" + intervals] if intervals else []),
        ]
    )
    return text + "\n", {
        "detection": detection_rows,
        "tracking": combined_rows,
        "per_sequence": sequence_rows,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows to CSV (nothing when there are none)."""
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_plots(results: dict, out_dir: Path) -> list[Path]:
    """F1-vs-IoU curves and a bar chart of HOTA and IDF1 per detector/tracker pair."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    curves = {d: e["detection"] for d, e in results.items() if e["detection"]}
    if curves:
        fig, ax = plt.subplots(figsize=(6, 4))
        for det, d in curves.items():
            taus = list(d["thresholds"])
            ax.plot(
                [float(t) for t in taus],
                [d["thresholds"][t]["F1"] for t in taus],
                marker="o",
                label=f"{det} (SD {d['SD']:.3f})",
            )
        ax.set_xlabel("IoU threshold")
        ax.set_ylabel("F1")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        path = out_dir / "detection_f1_vs_iou.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    pairs = [p for p in _pairs(results) if COMBINED in p[2]]
    if pairs:
        fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(pairs)), 4))
        width = 0.4
        xs = range(len(pairs))
        for shift, field in ((-width / 2, "HOTA"), (width / 2, "IDF1")):
            ax.bar(
                [x + shift for x in xs],
                [p[2][COMBINED].get(field, 0) for p in pairs],
                width,
                label=field,
            )
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"{d}\n{t}" for d, t, _ in pairs], fontsize=8)
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        path = out_dir / "tracking_hota_idf1.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "out_dir", type=Path, help="evaluation output folder (one dir per detector)"
    )
    parser.add_argument("--out", type=Path, help="where to write the report (default: out_dir)")
    parser.add_argument("--plots", action="store_true", help="also write PNG charts")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        metavar="N",
        help="add 95%% intervals from N bootstrap resamples over chunks (e.g. 1000)",
    )
    parser.add_argument(
        "--run-info",
        metavar="TEXT",
        help="one line saying which job and settings produced this report, shown under the title",
    )
    args = parser.parse_args(argv)
    try:
        results = load_results(args.out_dir)
    except (ValueError, OSError) as exc:
        sys.exit(f"error: {exc}")
    target = args.out or args.out_dir
    target.mkdir(parents=True, exist_ok=True)
    text, rows = build_report(results, args.bootstrap, args.run_info)
    (target / "report.md").write_text(text, encoding="utf-8")
    write_csv(target / "detection.csv", rows["detection"])
    write_csv(target / "tracking.csv", rows["tracking"])
    write_csv(target / "per_sequence.csv", rows["per_sequence"])
    written = write_plots(results, target) if args.plots else []
    print(text)
    print(f"wrote {target / 'report.md'}, CSV files{' and plots' if written else ''} to {target}")


if __name__ == "__main__":
    main()
