"""Build a tiny CDC-style release with moving fish for tracking and scoring tests."""

import json
from pathlib import Path

from PIL import Image

WIDTH, HEIGHT = 160, 120


def make_release(root: Path, chunks=(("01", "01"), ("02", "01")), frames=12, split="validate"):
    """Write manifest.json plus chunk folders; fish move right at constant speed.

    Each chunk has two fish (official track ids 5 and 9) that never overlap.
    """
    entries = []
    for vv, cc in chunks:
        stem = f"{vv}{cc}"
        folder = root / split / stem
        (folder / "images").mkdir(parents=True)
        frame_list, records = [], []
        for n in range(1, frames + 1):
            name = f"{stem}1{n:03d}.jpg"
            Image.new("RGB", (WIDTH, HEIGHT)).save(folder / "images" / name)
            frame_list.append({"number": n, "image": name, "source_number": n})
            for track_id, (x0, y) in ((5, (10, 20)), (9, (30, 80))):
                x, w, h = x0 + 3 * n, 24.0, 16.0
                records.append(
                    {
                        "image": name,
                        "track_id": track_id,
                        "bbox": {"x": float(x), "y": float(y), "width": w, "height": h},
                        "center": {"x": x + w / 2, "y": y + h / 2},
                    }
                )
        (folder / "annotations.json").write_text(json.dumps(records))
        entries.append(
            {
                "chunk_id": stem,
                "recording_id": f"rec{vv}",
                "video_id": int(vv),
                "chunk_number": int(cc),
                "split": split,
                "wave": "w1",
                "track_ids": [5, 9],
                "frame_count": frames,
                "frames": frame_list,
                "path": f"{split}/{stem}",
            }
        )
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "fps": 30, "chunks": entries})
    )
    return root
