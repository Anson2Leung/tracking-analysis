"""A release with three ``train`` recordings and one ``validate`` recording."""

import json
from pathlib import Path

from _synth_release import make_release


def make_reid_release(root: Path, frames: int = 12) -> Path:
    make_release(
        root, chunks=(("01", "01"), ("02", "01"), ("03", "01")), frames=frames, split="train"
    )
    train = json.loads((root / "manifest.json").read_text())["chunks"]
    make_release(root, chunks=(("04", "01"),), frames=frames, split="validate")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["chunks"] = train + manifest["chunks"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root
