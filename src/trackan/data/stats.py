"""Aggregate statistics of the official release, written as a Markdown report with histograms."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from trackan.data.release import Box, Chunk, load_release

SMALL, LARGE = 32**2, 96**2
IOU_OVERLAP = 0.3
HORIZONS = (1, 10)
STAT_HEAD = ["quantity", "n", "min", "median", "p90", "max"]


@dataclass
class Motion:
    """Center steps per frame and center errors of constant velocity / position guesses."""

    step_px: list = field(default_factory=list)
    step_rel: list = field(default_factory=list)
    cv_err: dict = field(default_factory=lambda: {k: [] for k in HORIZONS})
    cp_err: dict = field(default_factory=lambda: {k: [] for k in HORIZONS})

    def arrays(self) -> dict[str, np.ndarray]:
        """Flatten every list of per-track arrays into one array per quantity."""
        out = {"step_px": _cat(self.step_px), "step_rel": _cat(self.step_rel)}
        for k in HORIZONS:
            out[f"cv_err_{k}"] = _cat(self.cv_err[k])
            out[f"cp_err_{k}"] = _cat(self.cp_err[k])
        return out


def _cat(parts: list) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0)


def summary(values: Iterable[float]) -> dict[str, float]:
    """Count, min, median, 90th percentile and max."""
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return {"n": 0, "min": np.nan, "median": np.nan, "p90": np.nan, "max": np.nan}
    return {
        "n": int(v.size),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
        "max": float(v.max()),
    }


def counts(chunks: list[Chunk]) -> dict[str, int]:
    """Videos, chunks, frames, fish tracks, boxes and 10-in 10-out windows."""
    return {
        "videos": len({c.video_id for c in chunks}),
        "chunks": len(chunks),
        "frames": sum(c.frame_count for c in chunks),
        "tracks": sum(len(c.track_ids) for c in chunks),
        "boxes": sum(len(f.boxes) for c in chunks for f in c.frames),
        "windows": sum(c.n_windows for c in chunks),
    }


def size_buckets(boxes: Iterable[Box]) -> dict[str, float]:
    """Share of boxes in the COCO small, medium and large area buckets."""
    areas = np.array([b.w * b.h for b in boxes], dtype=float)
    if areas.size == 0:
        return {"small": np.nan, "medium": np.nan, "large": np.nan}
    return {
        "small": float(np.mean(areas < SMALL)),
        "medium": float(np.mean((areas >= SMALL) & (areas < LARGE))),
        "large": float(np.mean(areas >= LARGE)),
    }


def resolutions(chunks: list[Chunk]) -> dict[tuple[int, int], dict[str, int]]:
    """Videos and frames per distinct width x height."""
    videos: dict[tuple[int, int], set] = defaultdict(set)
    frames: Counter = Counter()
    for c in chunks:
        for f in c.frames:
            videos[f.width, f.height].add(c.video_id)
            frames[f.width, f.height] += 1
    return {k: {"videos": len(videos[k]), "frames": frames[k]} for k in sorted(frames)}


def tracks(chunk: Chunk) -> dict[int, np.ndarray]:
    """Per track, an (n_frames, 4) array of center x, center y, width, height in frame order."""
    out: dict[int, list] = defaultdict(list)
    for f in chunk.frames:
        for b in f.boxes:
            out[b.track_id].append((b.cx, b.cy, b.w, b.h))
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def _add_track(m: Motion, t: np.ndarray) -> None:
    """Add one track; guesses use frames t-1 and t, steps are also divided by sqrt(w * h)."""
    c = t[:, :2]
    d = np.linalg.norm(np.diff(c, axis=0), axis=1)
    m.step_px.append(d)
    m.step_rel.append(d / np.sqrt(t[:-1, 2] * t[:-1, 3]))
    for k in HORIZONS:
        if len(c) < k + 2:
            continue
        now, prev, future = c[1:-k], c[: -k - 1], c[k + 1 :]
        m.cv_err[k].append(np.linalg.norm(now + k * (now - prev) - future, axis=1))
        m.cp_err[k].append(np.linalg.norm(now - future, axis=1))


def motion(chunks: list[Chunk]) -> dict[str, np.ndarray]:
    """Center steps and constant velocity / position errors k frames ahead, over all tracks."""
    m = Motion()
    for chunk in chunks:
        for t in tracks(chunk).values():
            _add_track(m, t)
    return m.arrays()


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    iw = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    ih = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


def overlap_share(chunks: list[Chunk], thresh: float = IOU_OVERLAP) -> float:
    """Share of frames where some pair of fish boxes has IoU above thresh."""
    frames = [f for c in chunks for f in c.frames]
    if not frames:
        return np.nan
    hit = sum(
        any(iou(a, b) > thresh for i, a in enumerate(f.boxes) for b in f.boxes[i + 1 :])
        for f in frames
    )
    return hit / len(frames)


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(v)
    return "nan" if np.isnan(v) else f"{v:.3g}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in rows] + [""]


def _stat_rows(arrays: dict[str, np.ndarray], names: list[str]) -> list[list]:
    return [[n, *summary(arrays[n]).values()] for n in names]


def arrays_of(chunks: list[Chunk]) -> dict[str, np.ndarray]:
    """Every per-chunk, per-box and per-step quantity the report summarizes."""
    boxes = [b for c in chunks for f in c.frames for b in f.boxes]
    return {
        "chunk_length": np.array([c.frame_count for c in chunks], dtype=float),
        "fish_per_chunk": np.array([len(c.track_ids) for c in chunks], dtype=float),
        "box_width": np.array([b.w for b in boxes], dtype=float),
        "box_height": np.array([b.h for b in boxes], dtype=float),
        "box_area": np.array([b.w * b.h for b in boxes], dtype=float),
        "aspect_w_over_h": np.array([b.w / b.h for b in boxes], dtype=float),
        **motion(chunks),
    }


def counts_section(chunks: list[Chunk], manifest_counts: dict) -> list[str]:
    """Counts per split and wave, then the check against the manifest split_counts."""
    groups: dict[tuple[str, str], list[Chunk]] = defaultdict(list)
    for c in chunks:
        groups[c.split, c.wave].append(c)
    rows = [[s, w, *counts(cs).values()] for (s, w), cs in sorted(groups.items())]
    lines = ["## Counts", "", *_table(["split", "wave", *counts([])], rows)]
    for split, want in sorted(manifest_counts.items()):
        got = counts([c for c in chunks if c.split == split])
        ok = (got["chunks"], got["frames"], got["windows"]) == (
            want["chunks"],
            want["frames"],
            want["prediction_windows_10_10_stride_1"],
        )
        lines.append(f"- manifest split_counts, {split}: {'match' if ok else 'MISMATCH'}")
    return lines + [""]


def sizes_section(chunks: list[Chunk], arrays: dict[str, np.ndarray]) -> list[str]:
    """Size distributions, COCO size buckets and image resolutions."""
    names = ["chunk_length", "fish_per_chunk", "box_width", "box_height", "box_area"]
    buckets = size_buckets(b for c in chunks for f in c.frames for b in f.boxes)
    res = [[f"{w} x {h}", r["videos"], r["frames"]] for (w, h), r in resolutions(chunks).items()]
    return [
        "## Distributions (pixels, frames)",
        "",
        *_table(STAT_HEAD, _stat_rows(arrays, [*names, "aspect_w_over_h"])),
        "## COCO size buckets (share of boxes)",
        "",
        *_table(["small < 32^2", "medium", "large >= 96^2"], [list(buckets.values())]),
        "## Image resolutions",
        "",
        *_table(["width x height", "videos", "frames"], res),
    ]


def motion_section(chunks: list[Chunk], arrays: dict[str, np.ndarray]) -> list[str]:
    """Motion distributions and the box overlap share."""
    names = ["step_px", "step_rel"] + [f"{m}_err_{k}" for k in HORIZONS for m in ("cv", "cp")]
    return [
        "## Motion",
        "",
        "step_px is the center displacement between consecutive frames, step_rel the same",
        "divided by sqrt(w * h). cv_err_k and cp_err_k are the center errors in pixels of a",
        "constant velocity and a constant position guess k frames ahead, both from frames t-1, t.",
        "",
        *_table(STAT_HEAD, _stat_rows(arrays, names)),
        "## Box overlap",
        "",
        f"Share of frames with two fish boxes at IoU > {IOU_OVERLAP}: "
        f"{_fmt(overlap_share(chunks))}",
        "",
    ]


PLOTS = {
    "chunk_length": ("Chunk length", "frames", False),
    "fish_per_chunk": ("Fish per chunk", "fish", False),
    "box_area": ("Box area", "pixels^2", True),
    "aspect_w_over_h": ("Aspect ratio", "width / height", True),
    "step_px": ("Center step per frame", "pixels", False),
    "cv_err_10": ("Constant velocity error, 10 frames ahead", "pixels", False),
}


def _hist(path: Path, values: np.ndarray, title: str, xlabel: str, log: bool) -> None:
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
    v = values[np.isfinite(values)]
    bins: int | np.ndarray = 40
    if log and v.size and v.min() > 0 and v.max() > v.min():
        bins = np.geomspace(v.min(), v.max(), 40)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.hist(v, bins=bins, color="#3b6ea5")
    if path.stem == "box_area":
        for edge, label in ((SMALL, "32²"), (LARGE, "96²")):
            ax.axvline(edge, color="#c0504d", linestyle="--", linewidth=1)
            ax.text(edge, ax.get_ylim()[1] * 0.95, f" {label}", color="#c0504d", va="top")
    ax.set(title=title, xlabel=xlabel, ylabel="count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def manifest_split_counts(roots: list[str | Path]) -> dict[str, Counter]:
    """Train and validate split_counts summed over the manifests of all roots."""
    out: dict[str, Counter] = {}
    for root in map(Path, roots):
        m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for split, n in m.get("split_counts", {}).items():
            if split in ("train", "validate"):
                out.setdefault(split, Counter()).update(n)
    return out


def write_report(roots: list[str | Path], out: str | Path) -> Path:
    """Write report.md and histogram PNGs for the train and validate chunks under out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    loaded = load_release(
        roots, missing_annotations="skip", missing_images="skip"
    )  # unlabeled chunks
    chunks = [c for c in loaded if c.split in ("train", "validate")]
    arrays = arrays_of(chunks)
    body = counts_section(chunks, manifest_split_counts(roots))
    body += sizes_section(chunks, arrays) + motion_section(chunks, arrays)
    for name, (title, xlabel, log) in PLOTS.items():
        _hist(out / f"{name}.png", arrays[name], title, xlabel, log)
    head = ["# Dataset stats", "", f"Train and validate, {len(chunks)} chunks.", ""]
    figs = ["## Histograms", "", *(f"![{n}]({n}.png)" for n in PLOTS), ""]
    tail = [f"Generated in {time.perf_counter() - start:.1f} s.", ""]
    path = out / "report.md"
    path.write_text("\n".join(head + body + figs + tail), encoding="utf-8")
    return path


def list_chunks(roots: list[str | Path]) -> list[dict]:
    """One row per manifest chunk: split, frames listed, frames with an image file, labels.

    Reads only the manifests and checks which files exist, so it is cheap and shows at once
    whether a chunk can be scored (all frames present and an ``annotations.json``).
    """
    rows = []
    for root in map(Path, roots):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["chunks"]:
            folder = root / entry["path"]
            present = sum((folder / "images" / f["image"]).is_file() for f in entry["frames"])
            rows.append(
                {
                    "chunk": entry["chunk_id"],
                    "split": entry["split"],
                    "frames": len(entry["frames"]),
                    "with_image": present,
                    "labeled": (folder / "annotations.json").is_file(),
                }
            )
    return sorted(rows, key=lambda r: (r["split"], r["chunk"]))


def format_chunk_list(rows: list[dict]) -> str:
    """The chunk table as Markdown; ``complete`` means every frame has an image and labels exist."""
    lines = [
        "| chunk | split | frames | with image | labeled | complete |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        done = r["labeled"] and r["with_image"] == r["frames"]
        lines.append(
            f"| {r['chunk']} | {r['split']} | {r['frames']} | {r['with_image']} | "
            f"{'yes' if r['labeled'] else 'no'} | {'yes' if done else 'no'} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Write aggregate dataset statistics")
    parser.add_argument("roots", nargs="+", help="release root(s) holding manifest.json")
    parser.add_argument("--out", default="runs/stats", help="output folder (git ignores runs/)")
    parser.add_argument(
        "--list", action="store_true", help="only list the chunks and whether they are complete"
    )
    args = parser.parse_args()
    if args.list:
        print(format_chunk_list(list_chunks(args.roots)))
        return
    print(f"wrote {write_report(args.roots, args.out)}")


if __name__ == "__main__":
    main()
