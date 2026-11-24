"""Download the FishTrack23 Girder collection, allowing safe reruns.

Choose the destination explicitly::

    uv run --with girder-client python scripts/downloadfishtrack.py --out /path/to/fishtrack23
"""

import argparse
from pathlib import Path

from girder_client import GirderClient

API_URL = "https://viame.kitware.com/api/v1"
RESOURCE_ID = "65a140e8a4c218785d408b42"
RESOURCE_TYPE = "collection"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="destination directory for the download"
    )
    destination = parser.parse_args().out
    destination.mkdir(parents=True, exist_ok=True)

    print(f"Connecting to Girder API at {API_URL}...")
    client = GirderClient(apiUrl=API_URL)
    client.loadLocalMetadata(str(destination))

    print(f"Syncing {RESOURCE_TYPE} {RESOURCE_ID} into {destination}...")
    client.downloadResource(
        resourceId=RESOURCE_ID,
        dest=str(destination),
        resourceType=RESOURCE_TYPE,
        sync=True,
    )
    client.saveLocalMetadata(str(destination))

    print(f"Download complete. Data is in {destination}")


if __name__ == "__main__":
    main()
