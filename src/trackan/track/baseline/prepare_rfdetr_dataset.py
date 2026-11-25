"""Turn the YOLOX COCO tree into the layout RF-DETR trains on.

Input is the tree ``prepare_drive_release`` (or ``convert_viame_dive``) writes for YOLOX::

    <yolox>/train2017/shard_N/<image>.jpg
    <yolox>/val2017/shard_N/<image>.jpg
    <yolox>/annotations/instances_{train,val}2017.json

Output is RF-DETR's Roboflow-style COCO layout, with the validation split named ``valid``::

    <out>/train/_annotations.coco.json   <out>/train/shard_N -> <yolox>/train2017/shard_N
    <out>/valid/_annotations.coco.json   <out>/valid/shard_N -> <yolox>/val2017/shard_N

Images are not duplicated: each shard folder is a symlink to the YOLOX tree (``--copy``
copies it instead, and is used automatically where symlinks are not allowed). The annotation
files are copied as they are, because ``file_name`` is already relative to the split folder
(``shard_N/<image>.jpg``). The single class ``fish`` keeps its COCO id.

    uv run python -m trackan.track.baseline.prepare_rfdetr_dataset /path/to/fishtrack23_coco \
      --out /path/to/fishtrack23_rfdetr
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from trackan.data.coco import ConvertError

# YOLOX image folder, YOLOX annotation file -> RF-DETR split folder
SPLITS = {
    "train": ("train2017", "instances_train2017.json", "train"),
    "validate": ("val2017", "instances_val2017.json", "valid"),
}
ANNOTATION_NAME = "_annotations.coco.json"


def _link_folder(src: Path, dst: Path, copy: bool) -> None:
    """Make ``dst`` show the contents of ``src``: a symlink, or a copy where that fails."""
    if not copy:
        try:
            os.symlink(src.resolve(), dst, target_is_directory=True)
            return
        except OSError:  # symlinks not permitted (for example on Windows without privileges)
            pass
    shutil.copytree(src, dst)


def prepare(
    yolox_root: str | Path,
    out: str | Path,
    *,
    copy: bool = False,
    max_images: int | None = None,
    train_stride: int = 1,
    valid_stride: int = 1,
) -> dict[str, Path]:
    """Write the RF-DETR tree and return the annotation path per release split.

    ``train_stride`` / ``valid_stride`` keep every Nth image of that split. Neighbouring video
    frames are nearly identical, so a stride of 4 or 5 cuts an epoch several times over for
    little loss. ``max_images`` keeps about that many evenly spaced images per split (smoke
    runs).
    """
    if train_stride < 1 or valid_stride < 1:
        raise ConvertError("strides must be at least 1")
    strides = {"train": train_stride, "validate": valid_stride}
    yolox_root, out = Path(yolox_root), Path(out)
    if not yolox_root.is_dir():
        raise ConvertError(f"not a directory: {yolox_root}")
    if out.exists() and any(out.iterdir()):
        raise ConvertError(f"output directory is not empty: {out}; choose a new directory")
    for folder, ann_name, _ in SPLITS.values():
        for needed in (yolox_root / folder, yolox_root / "annotations" / ann_name):
            if not needed.exists():
                raise ConvertError(
                    f"{needed} not found; build the YOLOX COCO tree first "
                    "(see src/trackan/track/baseline/README.md)"
                )

    written: dict[str, Path] = {}
    for split, (folder, ann_name, target) in SPLITS.items():
        data = json.loads((yolox_root / "annotations" / ann_name).read_text(encoding="utf-8"))
        if len(data.get("categories", [])) != 1:
            raise ConvertError(f"{ann_name}: expected the single class 'fish'")
        if strides[split] > 1:
            data["images"] = data["images"][:: strides[split]]
            kept = {image["id"] for image in data["images"]}
            data["annotations"] = [a for a in data["annotations"] if a["image_id"] in kept]
        if max_images and len(data["images"]) > max_images:
            step = -(-len(data["images"]) // max_images)
            data["images"] = data["images"][::step]
            kept = {image["id"] for image in data["images"]}
            data["annotations"] = [a for a in data["annotations"] if a["image_id"] in kept]
        shards = sorted(p for p in (yolox_root / folder).iterdir() if p.is_dir())
        if not shards:
            raise ConvertError(f"{yolox_root / folder}: no shard folders")
        dest = out / target
        dest.mkdir(parents=True)
        for shard in shards:
            _link_folder(shard, dest / shard.name, copy)
        path = dest / ANNOTATION_NAME
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        written[split] = path
        print(
            f"{split} -> {target}: {len(data['images'])} images, "
            f"{len(data['annotations'])} boxes, {len(shards)} shard folder(s) -> {path}"
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "yolox_root", help="the YOLOX COCO tree (train2017/, val2017/, annotations/)"
    )
    parser.add_argument("--out", required=True, help="new, empty output directory")
    parser.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    parser.add_argument(
        "--max-images", type=int, help="keep about N evenly spaced images per split (smoke runs)"
    )
    parser.add_argument(
        "--train-stride", type=int, default=1, help="keep every Nth training image (default 1)"
    )
    parser.add_argument(
        "--valid-stride", type=int, default=1, help="keep every Nth validation image (default 1)"
    )
    args = parser.parse_args()
    try:
        prepare(
            args.yolox_root,
            args.out,
            copy=args.copy,
            max_images=args.max_images,
            train_stride=args.train_stride,
            valid_stride=args.valid_stride,
        )
    except (ConvertError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
