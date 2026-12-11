"""Freeze the baseline: run every baseline tracker on saved detections and keep the scores.

``freeze`` writes one split into ``BASE/<name>/``: per-chunk and combined scores for each
detector and tracker, the detection score, and a manifest (checksums of the detections, commit).
Finished files are skipped, so an interrupted run can simply be started again. ``table`` turns
all frozen splits into one Markdown summary. The settings are in ``baselines/v1/config.json``.

Every split also gets ``oracle`` results: the same trackers on ground-truth boxes. ``freeze``
makes them; ``oracle`` adds them to a split frozen without, leaving its other results alone.

    python -m trackan.score.baseline freeze --name comp-extra --release-root ROOT \\
      --dets-run RUNS/comp-extra-e10 --base RUNS/baseline-v1
    python -m trackan.score.baseline oracle --name comp-extra --release-root ROOT \\
      --base RUNS/baseline-v1
    python -m trackan.score.baseline table --base RUNS/baseline-v1 --out BASELINE.md

``--dets-run`` is a finished run folder holding ``<detector>/dets``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from trackan.data.release import load_release
from trackan.score import detect
from trackan.score.track import COMBINED, score
from trackan.track import run_tracker

DEFAULT_CONFIG = Path("baselines/v1/config.json")
ORACLE = "oracle"  # results on ground-truth boxes, listed next to the detectors


def load_config(path: Path) -> dict:
    """The baseline settings: detectors, trackers with their arguments, splits."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = {"version", "score_cut", "detectors", "trackers", "splits"} - set(config)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    if ORACLE in config["detectors"]:
        raise ValueError(f"{path}: no detector may be called {ORACLE!r}")
    return config


def checksum(dets_dir: Path) -> str:
    """One digest over every det file's name and text (line endings do not matter)."""
    files = sorted(dets_dir.glob("*.txt"))
    if not files:
        raise ValueError(f"no det files in {dets_dir}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def recordings(
    release_roots: Sequence[str], split: str, chunk_ids: Sequence[str] | None = None
) -> dict[str, str]:
    """``{chunk id: recording id}`` of a split (or of only ``chunk_ids``)."""
    chunks = load_release(
        list(release_roots),
        split=split,
        check=False,
        missing_annotations="skip",
        missing_images="skip",
        chunk_ids=chunk_ids,
    )
    return {c.chunk_id: c.recording_id for c in chunks}


def halves(recordings: dict[str, str]) -> dict[str, list[str]]:
    """Split chunk ids into ``holdout`` and ``tune``, keeping each recording in one half.

    Recordings are ordered by a hash of their id and dealt out alternately, so the assignment is
    the same everywhere and is made without looking at any score.
    """
    ordered = sorted(set(recordings.values()), key=lambda r: hashlib.sha256(r.encode()).digest())
    tune = set(ordered[0::2])
    return {
        "holdout": sorted(c for c, r in recordings.items() if r not in tune),
        "tune": sorted(c for c, r in recordings.items() if r in tune),
    }


def subset(scores: dict, chunks: Sequence[str]) -> dict:
    """Part of a ``score()`` result with its own combined counts and pooled IDF1.

    Pooled HOTA and MOTA cannot be rebuilt from the per-chunk values, so they are ``None``.
    """
    part = {c: scores[c] for c in chunks if c in scores}
    total = {k: sum(v[k] for v in part.values()) for k in ("IDTP", "IDFN", "IDFP", "IDSW")}
    denominator = 2 * total["IDTP"] + total["IDFN"] + total["IDFP"]
    total["IDF1"] = 2 * total["IDTP"] / denominator if denominator else 0.0
    total["HOTA"] = total["MOTA"] = None
    return {**part, COMBINED: total}


def _half_table(manifest: dict, folder: Path) -> list[str]:
    """Pooled IDF1 of the tune and holdout halves; counts only, no recording ids."""
    parts = halves(manifest["recordings"])
    rows, sizes = [], {}
    for detector in [*sorted(manifest["checksums"]), ORACLE]:
        for label in manifest["trackers"]:
            result = folder / detector / f"{label}.json"
            if not result.is_file():
                continue
            scores = json.loads(result.read_text(encoding="utf-8"))
            cells = []
            for half in ("tune", "holdout"):
                part = subset(scores, parts[half])
                cells.append(f"{part[COMBINED]['IDF1'] * 100:.2f}")
                scored = [c for c in part if c != COMBINED]
                sizes[half] = (
                    f"{len({manifest['recordings'][c] for c in scored})} recordings, "
                    f"{len(scored)} chunks, {sum(part[c].get('GT_Dets', 0) for c in scored)} boxes"
                )
            rows.append(f"| {detector} / {label} | {' | '.join(cells)} |")
    if not rows:
        return []
    described = "; ".join(f"{half}: {text}" for half, text in sizes.items())
    return [
        "",
        f"Halves by recording ({described}).",
        "",
        "| detector / tracker | tune IDF1 | holdout IDF1 |",
        "|---|---|---|",
        *rows,
    ]


def write_json(path: Path, value) -> None:
    """Write through a temporary file, so a stopped job leaves no half-written result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def commit() -> str:
    """The code's git commit, with ``+changes`` if the working tree differs from it."""
    here = Path(__file__).parent

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return git("rev-parse", "--short", "HEAD") + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def track_and_score(
    release_roots: Sequence[str],
    split: str,
    dets: Path | None,
    spec: str,
    args: list[str],
    tracks: Path,
    chunks: Sequence[str] | None = None,
) -> dict:
    """Run one tracker over saved detections (``None``: ground-truth boxes) and score it.

    ``chunks`` limits the run to those chunks of the split.
    """
    boxes = ["--from-release"] if dets is None else ["--detections", str(dets)]
    only = ["--chunks", *chunks] if chunks else []
    run_tracker.main(
        ["--release-root", *release_roots, "--split", split, *boxes, *only,
         "--tracker", spec, "--out", str(tracks), "--overwrite", *args]
    )  # fmt: skip
    return score(tracks, split, release_roots=list(release_roots), chunk_ids=chunks or None)


def freeze(
    config: dict,
    name: str,
    release_roots: Sequence[str],
    dets_run: Path,
    base: Path,
    detection: bool = True,
) -> Path:
    """Score every baseline tracker of one split into ``base/name``."""
    if name not in config["splits"]:
        raise ValueError(f"unknown split name {name!r}; use {', '.join(config['splits'])}")
    split = config["splits"][name]["split"]
    chunks = config["splits"][name].get("chunks")  # only these chunks of the split
    out = base / name
    detectors = {d: dets_run / d / "dets" for d in config["detectors"]}
    manifest = {
        "name": name,
        "split": split,
        "commit": commit(),
        "version": config["version"],
        "trackers": config["trackers"],
        "dets_run": str(dets_run),
        "checksums": {d: checksum(folder) for d, folder in detectors.items()},
        "recordings": recordings(release_roots, split, chunks),
        **({"chunks": list(chunks)} if chunks else {}),
    }
    old_path = out / "manifest.json"
    if old_path.is_file():
        old = json.loads(old_path.read_text(encoding="utf-8"))
        for key in ("checksums", "trackers", "commit"):
            if old[key] != manifest[key]:
                raise ValueError(f"{out} was started with different {key}; use a new --base")
    write_json(old_path, manifest)
    for detector, dets in detectors.items():
        for label, tracker in config["trackers"].items():
            target = out / detector / f"{label}.json"
            if target.is_file():
                print(f"{target} exists, skipping", flush=True)
                continue
            print(f"=== {name}: {detector} / {label}", flush=True)
            scores = track_and_score(
                release_roots,
                split,
                dets,
                tracker["spec"],
                tracker["args"],
                out / detector / "tracks" / label,
                chunks,
            )
            write_json(target, scores)
        target = out / detector / "detection_score.json"
        if detection and not target.is_file():
            print(f"=== {name}: {detector} detection score", flush=True)
            detect.main(
                ["--release-root", *release_roots, "--split", split, "--detections", str(dets),
                 *(["--chunks", *chunks] if chunks else []), "--sweep-conf", "--json", str(target)]
            )  # fmt: skip
    freeze_oracle(name, release_roots, base)
    return out


def freeze_oracle(name: str, release_roots: Sequence[str], base: Path) -> Path:
    """Score the trackers of a frozen split on ground-truth boxes into ``base/name/oracle``."""
    frozen = base / name / "manifest.json"
    if not frozen.is_file():
        raise ValueError(f"{frozen} is missing: freeze this split first")
    manifest = json.loads(frozen.read_text(encoding="utf-8"))
    out = base / name / ORACLE
    todo = {
        label: tracker
        for label, tracker in manifest["trackers"].items()
        if not (out / f"{label}.json").is_file()
    }
    if not todo:
        print(f"{out} is complete, skipping", flush=True)
        return out
    split, chunks = manifest["split"], manifest.get("chunks")
    if recordings(release_roots, split, chunks) != manifest["recordings"]:
        raise ValueError(f"{', '.join(release_roots)}: not the chunks {frozen} was made from")
    record = {"commit": commit(), "trackers": manifest["trackers"]}
    old_path = out / "manifest.json"
    if old_path.is_file() and json.loads(old_path.read_text(encoding="utf-8")) != record:
        raise ValueError(f"{out} was started with a different commit or trackers; delete it")
    write_json(old_path, record)
    for label, tracker in todo.items():
        print(f"=== {name}: {ORACLE} / {label}", flush=True)
        scores = track_and_score(
            release_roots,
            split,
            None,
            tracker["spec"],
            tracker["args"],
            out / "tracks" / label,
            chunks,
        )
        write_json(out / f"{label}.json", scores)
    return out


def summary_table(base: Path, config: dict | None = None) -> str:
    """Markdown summary of every frozen split: combined scores only, nothing per chunk."""
    manifests = sorted(base.glob("*/manifest.json"))
    if not manifests:
        raise ValueError(f"{base}: no frozen splits")
    lines = [
        "# Frozen baseline",
        "",
        "Percent values except ID switches. Pooled over all chunks (CDC Document 04 scoring).",
    ]
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        folder = path.parent
        lines += [
            "",
            f"## {manifest['name']}",
            "",
            f"Commit `{manifest['commit']}`, baseline {manifest['version']}.",
            "`oracle` rows are the same trackers on ground-truth boxes.",
            "",
        ]
        oracle = folder / ORACLE / "manifest.json"
        if oracle.is_file():
            made = json.loads(oracle.read_text(encoding="utf-8"))["commit"]
            if made != manifest["commit"]:
                lines[-1:] = [f"Oracle commit `{made}`.", ""]
        detection = []
        for found in sorted(folder.glob("*/detection_score.json")):
            d = json.loads(found.read_text(encoding="utf-8"))
            detection.append(f"| {found.parent.name} | {d['SD']:.4f} |")
        if detection:
            lines += ["| detector | SD at conf 0.5 |", "|---|---|", *detection, ""]
        lines += ["| detector / tracker | IDF1 | HOTA | MOTA | IDSW |", "|---|---|---|---|---|"]
        for detector in [*sorted(manifest["checksums"]), ORACLE]:
            for label in manifest["trackers"]:
                result = folder / detector / f"{label}.json"
                if not result.is_file():
                    lines.append(f"| {detector} / {label} | missing | | | |")
                    continue
                c = json.loads(result.read_text(encoding="utf-8"))[COMBINED]
                lines.append(
                    f"| {detector} / {label} | {c['IDF1'] * 100:.2f} | {c['HOTA'] * 100:.2f} | "
                    f"{c['MOTA'] * 100:.2f} | {c['IDSW']} |"
                )
        split = (config or {}).get("splits", {}).get(manifest["name"], {})
        if split.get("role") == "holdout":
            lines += _half_table(manifest, folder)
        digests = ", ".join(f"{d} `{h[:12]}`" for d, h in manifest["checksums"].items())
        lines += ["", f"Detection checksums: {digests}"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("freeze", help="score the baseline trackers on one split")
    one.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    one.add_argument("--name", required=True, help="split name in the config")
    one.add_argument("--release-root", nargs="+", required=True)
    one.add_argument("--dets-run", required=True, type=Path, help="folder with <detector>/dets")
    one.add_argument("--base", required=True, type=Path, help="baseline output folder")
    one.add_argument("--no-detection-score", action="store_true")
    only = commands.add_parser("oracle", help="add ground-truth-box results to a frozen split")
    only.add_argument("--name", required=True, help="split name in the baseline")
    only.add_argument("--release-root", nargs="+", required=True)
    only.add_argument("--base", required=True, type=Path, help="frozen baseline folder")
    two = commands.add_parser("table", help="write the Markdown summary")
    two.add_argument("--base", required=True, type=Path)
    two.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    two.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            out = freeze(
                load_config(args.config),
                args.name,
                args.release_root,
                args.dets_run,
                args.base,
                not args.no_detection_score,
            )
            print(f"Done. Frozen split is in {out}")
        elif args.command == "oracle":
            out = freeze_oracle(args.name, args.release_root, args.base)
            print(f"Done. Oracle results are in {out}")
        else:
            args.out.write_text(
                summary_table(args.base, load_config(args.config)), encoding="utf-8"
            )
            print(f"wrote {args.out}")
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
