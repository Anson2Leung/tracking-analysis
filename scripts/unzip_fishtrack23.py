"""Verify and unzip the preprocessed FishTrack23 release from Google Drive.

The Drive folder holds one ``shard_N/`` folder per shard (``shard_1`` ..
``shard_4``). Each contains::

    fishtrack23_release_shard_N_partXX_of_YY.zip   whole chunks, unzip independently
    SHA256SUMS_shard_N.txt                         checksums of the zips
    manifest_shard_N.json                          copy of the manifest (not needed)

Every part is extracted into the SAME output directory, giving the layout that
``trackan.data.release.load_release`` reads::

    <out>/shard_N/manifest.json      (from part 01)
    <out>/shard_N/train/...          (and validate/... in shard_4)

Usage::

    python scripts/unzip_fishtrack23.py /path/to/download --out /path/to/fishtrack23_release
    python scripts/unzip_fishtrack23.py /path/to/download --out ... --shards 1 4

``download`` is the directory holding the ``shard_N`` folders (a single shard
folder also works). Chunk ids restart in every shard, so load shards one at a
time (each ``<out>/shard_N`` is its own root).

Checksums are verified before extraction (``--skip-verify`` to disable). Reruns
are safe: finished zips are recorded in ``<out>/.unzipped`` and files already
present with the right size are not rewritten. Entries that would escape
``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

MARKER = ".unzipped"
ZIP_RE = re.compile(r"^fishtrack23_release_shard_(\d+)_part(\d+)_of_(\d+)\.zip$")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    """Parse ``<hash>  <name>`` lines (``*name`` binary marker tolerated)."""
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            sums[Path(parts[1].lstrip("*")).name] = parts[0].lower()
    return sums


def discover(download_dir: Path, shards: set[int] | None) -> dict[int, list[Path]]:
    """Group part zips by shard number, ordered by part."""
    found: dict[int, list[tuple[int, Path]]] = {}
    for path in download_dir.rglob("*.zip"):
        match = ZIP_RE.match(path.name)
        if not match:
            continue
        shard, part, _total = (int(g) for g in match.groups())
        if shards is None or shard in shards:
            found.setdefault(shard, []).append((part, path))
    return {s: [p for _, p in sorted(parts)] for s, parts in sorted(found.items())}


def check_complete(shard: int, zips: list[Path]) -> None:
    totals = {int(ZIP_RE.match(z.name).group(3)) for z in zips}
    parts = {int(ZIP_RE.match(z.name).group(2)) for z in zips}
    if len(totals) != 1 or parts != set(range(1, totals.copy().pop() + 1)):
        raise SystemExit(
            f"shard_{shard}: incomplete or inconsistent parts "
            f"(have {sorted(parts)}, expected 1..{sorted(totals)})"
        )


def verify(shard: int, zips: list[Path]) -> None:
    sums_files = [p for p in zips[0].parent.glob(f"SHA256SUMS_shard_{shard}.txt")] or list(
        zips[0].parent.parent.rglob(f"SHA256SUMS_shard_{shard}.txt")
    )
    if not sums_files:
        raise SystemExit(
            f"shard_{shard}: SHA256SUMS_shard_{shard}.txt not found "
            "(download it, or pass --skip-verify)"
        )
    expected = read_checksums(sums_files[0])
    for zip_path in zips:
        want = expected.get(zip_path.name)
        if want is None:
            raise SystemExit(f"{zip_path.name}: not listed in {sums_files[0].name}")
        print(f"  verifying {zip_path.name}")
        if sha256_of(zip_path) != want:
            raise SystemExit(f"{zip_path.name}: SHA256 mismatch - re-download this file")


def extract(zip_path: Path, out_dir: Path) -> tuple[int, int]:
    """Extract into out_dir; return (extracted, skipped) file counts."""
    root = out_dir.resolve()
    extracted = skipped = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            target = (root / name).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                print(f"  skipping unsafe path: {info.filename}", file=sys.stderr)
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.is_file() and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            extracted += 1
    return extracted, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("download_dir", type=Path, help="directory holding the shard_N folders")
    parser.add_argument("--out", type=Path, required=True, help="destination (fishtrack23_release)")
    parser.add_argument(
        "--shards", type=int, nargs="+", help="only these shard numbers (default: all found)"
    )
    parser.add_argument("--skip-verify", action="store_true", help="do not check SHA256SUMS")
    args = parser.parse_args()

    if not args.download_dir.is_dir():
        parser.error(f"not a directory: {args.download_dir}")
    shard_zips = discover(args.download_dir, set(args.shards) if args.shards else None)
    if not shard_zips:
        parser.error(
            f"no fishtrack23_release_shard_N_partXX_of_YY.zip files found in {args.download_dir}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    marker_path = args.out / MARKER
    done = set(marker_path.read_text().splitlines()) if marker_path.exists() else set()

    for shard, zips in shard_zips.items():
        print(f"shard_{shard}: {len(zips)} part(s)")
        check_complete(shard, zips)
        pending = [z for z in zips if f"{z.name}:{z.stat().st_size}" not in done]
        if not args.skip_verify and pending:
            verify(shard, pending)
        for zip_path in zips:
            key = f"{zip_path.name}:{zip_path.stat().st_size}"
            if key in done:
                print(f"  {zip_path.name}: already extracted, skipping")
                continue
            print(f"  extracting {zip_path.name}")
            try:
                extracted, skipped = extract(zip_path, args.out)
            except (zipfile.BadZipFile, OSError) as exc:
                raise SystemExit(f"{zip_path.name}: FAILED: {exc}") from exc
            print(f"    {extracted} extracted, {skipped} already present")
            with marker_path.open("a") as fh:
                fh.write(key + "\n")
        if not (args.out / f"shard_{shard}" / "manifest.json").is_file():
            raise SystemExit(f"shard_{shard}: manifest.json missing after extraction")

    print(f"Done. Each shard is its own release root under {args.out}")


if __name__ == "__main__":
    main()
