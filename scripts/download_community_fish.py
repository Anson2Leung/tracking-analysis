"""Download LILA Community Fish Detection metadata and images from public S3.

Usage from the repository root::

    uv run python scripts/download_community_fish.py --out data/community-fish
    uv run python scripts/download_community_fish.py --out data/community-fish --prefix marine_detect
    uv run python scripts/download_community_fish.py --out /scratch/user/community-fish --metadata-only

You must choose the destination with ``--out``. The metadata ZIP is stored
there, and images sync into ``<out>/images``. Image downloads use the AWS CLI.
The image collection is large; ``--metadata-only`` downloads just the annotations, and
``--prefix`` restricts the S3 key prefix.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

METADATA_URL = (
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/"
    "community-fish-detection-dataset-2026/community_fish_detector_20261029.json.zip"
)
IMAGES_S3 = (
    "s3://us-west-2.opendata.source.coop/agentmorris/lila-wildlife/"
    "community-fish-detection-dataset-2026/images/"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="destination directory for metadata and images"
    )
    parser.add_argument("--metadata-only", action="store_true", help="skip downloading images")
    parser.add_argument(
        "--prefix", help="optional image key prefix to download from the images folder"
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    metadata = args.out / "community_fish_detector_20261029.json.zip"
    if metadata.is_file() and zipfile.is_zipfile(metadata):
        print(f"Keeping existing metadata archive: {metadata}")
    else:
        print(f"Downloading metadata to {metadata}")
        with tempfile.NamedTemporaryFile(
            prefix=metadata.name + ".", suffix=".part", dir=args.out, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            urllib.request.urlretrieve(METADATA_URL, temporary_path)
            if not zipfile.is_zipfile(temporary_path):
                raise OSError("downloaded metadata is not a valid ZIP archive")
            temporary_path.replace(metadata)
        finally:
            temporary_path.unlink(missing_ok=True)

    if args.metadata_only:
        return
    if not shutil.which("aws"):
        parser.error(
            "AWS CLI is required for image downloads; install it and ensure 'aws' is on PATH"
        )

    destination = args.out / "images"
    destination.mkdir(parents=True, exist_ok=True)
    source = IMAGES_S3 + (args.prefix.strip("/") + "/" if args.prefix else "")
    command = ["aws", "s3", "sync", "--no-sign-request", source, str(destination)]
    print("Downloading images with AWS CLI; this dataset is very large.")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
