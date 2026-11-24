"""Stream LILA Community Fish Detection COCO annotations into COCO or YOLO layouts.

Usage from the repository root after downloading metadata and images::

    uv run python -m trackan.data.community_fish data/community-fish/community_fish_detector_20261029.json.zip --images data/community-fish/images --out data/community-fish-coco --format coco
    uv run python -m trackan.data.community_fish data/community-fish/community_fish_detector_20261029.json.zip --images data/community-fish/images --out data/community-fish-yolo --format yolo

The converter writes a single ``fish`` class. COCO JSON is written per split;
YOLO output includes normalized labels and ``dataset.yaml``. Images are
symlinked by default; use ``--copy-images`` to copy them. For a ZIP containing
multiple JSON files, select one with ``--member``. Replace existing generated
outputs only with ``--overwrite``. JSON arrays are streamed and joined through
a temporary SQLite index, so temporary disk space is needed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sqlite3
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import BinaryIO

import ijson

SPLIT_SUFFIX = re.compile(r"_(train|val|valid|validation|test)$", re.IGNORECASE)
SPLITS = {"train", "val", "valid", "validation", "test"}


@contextmanager
def _json_stream(path: Path, member: str | None) -> Iterator[BinaryIO]:
    """Open a COCO JSON file or one JSON member from a metadata ZIP."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            choices = [name for name in archive.namelist() if name.lower().endswith(".json")]
            if member:
                if member not in choices:
                    raise ValueError(f"{member!r} is not a JSON member of {path}")
                name = member
            elif len(choices) == 1:
                name = choices[0]
            else:
                raise ValueError(
                    f"{path} contains {len(choices)} JSON files; choose one with --member"
                )
            with archive.open(name) as stream:
                yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def _items(path: Path, member: str | None, prefix: str) -> Iterator[dict]:
    with _json_stream(path, member) as stream:
        yield from ijson.items(stream, prefix, use_float=True)


def _metadata(path: Path, member: str | None) -> tuple[dict, list[dict], dict[int, str]]:
    with _json_stream(path, member) as stream:
        info = next(ijson.items(stream, "info", use_float=True), {})
    licenses = list(_items(path, member, "licenses.item"))
    categories = {
        int(item["id"]): str(item["name"]) for item in _items(path, member, "categories.item")
    }
    fish_ids = {
        category_id for category_id, name in categories.items() if name.casefold() == "fish"
    }
    if not fish_ids:
        raise ValueError(
            f"COCO metadata has no 'fish' category; found {sorted(categories.values())}"
        )
    return info, licenses, {category_id: "fish" for category_id in fish_ids}


def _split(image: dict) -> str:
    """Infer split from a COCO field, directory component, or LILA filename suffix."""
    field = str(image.get("split", "")).casefold()
    if field in SPLITS:
        return "val" if field in {"valid", "validation"} else field

    path = PurePosixPath(str(image["file_name"]).replace("\\", "/"))
    suffix = SPLIT_SUFFIX.search(path.stem)
    if suffix:
        name = suffix.group(1).casefold()
        return "val" if name in {"valid", "validation"} else name
    for component in reversed(path.parts[:-1]):
        name = component.casefold()
        if name in SPLITS:
            return "val" if name in {"valid", "validation"} else name
    return "train"


def _find_image(root: Path, file_name: str) -> Path | None:
    path = PurePosixPath(file_name.replace("\\", "/"))
    candidates = [root.joinpath(*path.parts), root / path.name]
    match = SPLIT_SUFFIX.search(path.stem)
    if match:
        stripped = path.stem[: match.start()] + path.suffix
        candidates.extend((root / stripped, root.joinpath(*path.parts[:-1], stripped)))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _prepare(out: Path, fmt: str, overwrite: bool) -> None:
    targets = [out / "images"]
    targets += (
        [out / "labels", out / "dataset.yaml"]
        if fmt == "yolo"
        else [out / f"{split}.json" for split in ("train", "val", "test")]
    )
    existing = [path for path in targets if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise ValueError(f"{out} already holds a converted dataset; pass --overwrite to replace it")
    for path in existing:
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
    out.mkdir(parents=True, exist_ok=True)


def _check_paths(images_root: Path, out: Path) -> None:
    """Reject overlapping source and output trees before overwrite can remove inputs."""
    source, destination = images_root.resolve(), out.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("--images and --out must be separate, non-overlapping directories")


def _normalise_box(annotation: dict, width: int, height: int) -> tuple[float, float, float, float]:
    try:
        x, y, w, h = (float(value) for value in annotation["bbox"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"annotation {annotation.get('id')}: invalid COCO bbox") from exc
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError(f"annotation {annotation.get('id')}: bbox must be finite and non-empty")
    if width <= 0 or height <= 0:
        raise ValueError(f"image {annotation.get('image_id')}: invalid dimensions")
    return x, y, w, h


def convert(
    annotation_path: str | Path,
    images_root: str | Path,
    out: str | Path,
    fmt: str,
    member: str | None = None,
    copy_images: bool = False,
    overwrite: bool = False,
) -> dict[str, tuple[int, int]]:
    """Convert COCO metadata using SQLite for bounded-memory annotation indexing."""
    if fmt not in {"coco", "yolo"}:
        raise ValueError("format must be 'coco' or 'yolo'")
    annotations = Path(annotation_path)
    image_root, out = Path(images_root), Path(out)
    if not image_root.is_dir():
        raise ValueError(f"image directory does not exist: {image_root}")
    _check_paths(image_root, out)

    info, licenses, fish_categories = _metadata(annotations, member)
    fish_ids = set(fish_categories)

    # SQLite keeps metadata and annotation joins on disk instead of retaining millions
    # of Python dictionaries in memory. It also allows annotation/image order to vary.
    with TemporaryDirectory(prefix="trackan-community-fish-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "index.sqlite")
        db.execute(
            "CREATE TABLE images (id INTEGER PRIMARY KEY, split TEXT, source TEXT, "
            "name TEXT, width INTEGER, height INTEGER, file_json TEXT)"
        )
        db.execute("CREATE TABLE annotations (id INTEGER PRIMARY KEY, image_id INTEGER, data TEXT)")
        db.execute("CREATE UNIQUE INDEX image_name_per_split ON images(split, name COLLATE NOCASE)")

        missing = 0
        for image in _items(annotations, member, "images.item"):
            image_id = int(image["id"])
            split = _split(image)
            src = _find_image(image_root, str(image["file_name"]))
            if src is None:
                missing += 1
                continue
            name = src.name
            try:
                db.execute(
                    "INSERT INTO images VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        image_id,
                        split,
                        str(src.resolve()),
                        name,
                        int(image["width"]),
                        int(image["height"]),
                        json.dumps(image, separators=(",", ":")),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"duplicate image id or basename in {split}: {name}") from exc

        if db.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0:
            raise ValueError("no metadata images were found under the image directory")

        for annotation in _items(annotations, member, "annotations.item"):
            category_id = int(annotation["category_id"])
            if category_id not in fish_ids:
                continue
            image_id = int(annotation["image_id"])
            if db.execute("SELECT 1 FROM images WHERE id = ?", (image_id,)).fetchone() is None:
                continue
            row = dict(annotation)
            row["category_id"] = 1
            db.execute(
                "INSERT INTO annotations VALUES (?, ?, ?)",
                (int(annotation["id"]), image_id, json.dumps(row, separators=(",", ":"))),
            )
        db.commit()

        _prepare(out, fmt, overwrite)
        totals: dict[str, tuple[int, int]] = {}
        split_names = [
            row[0] for row in db.execute("SELECT DISTINCT split FROM images ORDER BY split")
        ]
        for split in split_names:
            image_dir = out / "images" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            coco_path = out / f"{split}.json"
            coco_stream = coco_path.open("w", encoding="utf-8") if fmt == "coco" else None
            if coco_stream:
                coco_stream.write(
                    '{"info":'
                    + json.dumps(info, separators=(",", ":"))
                    + ',"licenses":'
                    + json.dumps(licenses, separators=(",", ":"))
                    + ',"categories":[{"id":1,"name":"fish","supercategory":"animal"}],"images":[\n'
                )

            image_count = box_count = 0
            first_image = True
            for row in db.execute(
                "SELECT id, source, name, width, height, file_json FROM images "
                "WHERE split = ? ORDER BY id",
                (split,),
            ):
                image_id, source, name, width, height, raw_image = row
                src = Path(source)
                dst = image_dir / name
                if copy_images:
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src)

                image_data = json.loads(raw_image)
                image_data["file_name"] = f"images/{split}/{name}"
                if coco_stream:
                    if not first_image:
                        coco_stream.write(",\n")
                    coco_stream.write(json.dumps(image_data, separators=(",", ":")))
                first_image = False

                label_path = out / "labels" / split / f"{Path(name).stem}.txt"
                if fmt == "yolo":
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    with label_path.open("w", encoding="utf-8") as labels:
                        for (raw_annotation,) in db.execute(
                            "SELECT data FROM annotations WHERE image_id = ? ORDER BY id",
                            (image_id,),
                        ):
                            ann = json.loads(raw_annotation)
                            x, y, w, h = _normalise_box(ann, width, height)
                            values = (
                                (x + w / 2) / width,
                                (y + h / 2) / height,
                                w / width,
                                h / height,
                            )
                            if any(value < 0 or value > 1 for value in values):
                                raise ValueError(
                                    f"annotation {ann['id']}: normalized box is outside [0, 1]"
                                )
                            labels.write("0 " + " ".join(f"{value:.8f}" for value in values) + "\n")
                            box_count += 1
                image_count += 1

            if coco_stream:
                coco_stream.write('\n],"annotations":[\n')
                first_annotation = True
                for raw_annotation, width, height in db.execute(
                    "SELECT a.data, i.width, i.height FROM annotations a "
                    "JOIN images i ON i.id = a.image_id WHERE i.split = ? "
                    "ORDER BY a.image_id, a.id",
                    (split,),
                ):
                    ann = json.loads(raw_annotation)
                    _normalise_box(ann, width, height)
                    if not first_annotation:
                        coco_stream.write(",\n")
                    coco_stream.write(raw_annotation)
                    first_annotation = False
                    box_count += 1
                coco_stream.write("\n]}\n")
                coco_stream.close()
            totals[split] = (image_count, box_count)

        if missing:
            print(f"Skipped {missing} metadata images not found in {image_root}")
        if fmt == "yolo":
            (out / "dataset.yaml").write_text(
                f"path: {out.resolve()}\n"
                + "".join(f"{split}: images/{split}\n" for split in split_names)
                + "names:\n  0: fish\n",
                encoding="utf-8",
            )
        db.close()
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="COCO JSON or metadata ZIP")
    parser.add_argument("--member", help="JSON member inside the ZIP when it has multiple files")
    parser.add_argument(
        "--images", type=Path, required=True, help="downloaded source images folder"
    )
    parser.add_argument("--out", type=Path, required=True, help="output dataset directory")
    parser.add_argument("--format", choices=("coco", "yolo"), required=True)
    parser.add_argument(
        "--copy-images", action="store_true", help="copy rather than symlink images"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        totals = convert(
            args.annotations,
            args.images,
            args.out,
            args.format,
            args.member,
            args.copy_images,
            args.overwrite,
        )
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, sqlite3.Error) as exc:
        parser.error(str(exc))
    for split, (images, boxes) in totals.items():
        print(f"{split}: {images} images, {boxes} fish boxes")


if __name__ == "__main__":
    main()
