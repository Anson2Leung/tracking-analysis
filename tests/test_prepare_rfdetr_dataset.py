"""Tests for the YOLOX COCO tree -> RF-DETR layout conversion and the training entry point."""

import json

import pytest
from PIL import Image

from trackan.data.coco import CATEGORIES, ConvertError
from trackan.track.baseline import train_rfdetr
from trackan.track.baseline.prepare_rfdetr_dataset import prepare


def _yolox_tree(root, shards=("shard_1", "shard_4")):
    for folder, ann, split in (
        ("train2017", "instances_train2017.json", "t"),
        ("val2017", "instances_val2017.json", "v"),
    ):
        images, annotations = [], []
        for number, shard in enumerate(shards, start=1):
            (root / folder / shard).mkdir(parents=True)
            name = f"{split}{number}.jpg"
            Image.new("RGB", (32, 24)).save(root / folder / shard / name)
            images.append({"id": number, "file_name": f"{shard}/{name}", "width": 32, "height": 24})
            annotations.append(
                {
                    "id": number,
                    "image_id": number,
                    "category_id": 1,
                    "bbox": [1, 2, 3, 4],
                    "area": 12,
                }
            )
        (root / "annotations").mkdir(exist_ok=True)
        (root / "annotations" / ann).write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES})
        )


def test_builds_roboflow_layout(tmp_path):
    _yolox_tree(tmp_path / "coco")
    written = prepare(tmp_path / "coco", tmp_path / "rf", copy=True)
    assert set(written) == {"train", "validate"}
    for split in ("train", "valid"):
        data = json.loads((tmp_path / "rf" / split / "_annotations.coco.json").read_text())
        assert [c["name"] for c in data["categories"]] == ["fish"]
        assert len(data["images"]) == len(data["annotations"]) == 2
        for image in data["images"]:  # file_name resolves relative to the split folder
            assert (tmp_path / "rf" / split / image["file_name"]).is_file()


def test_refuses_non_empty_output(tmp_path):
    _yolox_tree(tmp_path / "coco")
    (tmp_path / "rf").mkdir()
    (tmp_path / "rf" / "x").write_text("")
    with pytest.raises(ConvertError, match="not empty"):
        prepare(tmp_path / "coco", tmp_path / "rf")


def test_missing_yolox_tree_is_explained(tmp_path):
    (tmp_path / "coco").mkdir()
    with pytest.raises(ConvertError, match="build the YOLOX COCO tree"):
        prepare(tmp_path / "coco", tmp_path / "rf")


def test_train_kwargs(tmp_path):
    args = train_rfdetr.argparse.Namespace(
        dataset_dir=tmp_path / "d",
        output_dir=tmp_path / "o",
        epochs=3,
        batch_size=4,
        grad_accum_steps=2,
        num_workers=1,
        lr=None,
        seed=7,
        device="cuda:0",
        resume=None,
    )
    kwargs = train_rfdetr.build_train_kwargs(args)
    assert kwargs["epochs"] == 3 and kwargs["seed"] == 7 and kwargs["device"] == "cuda:0"
    assert "lr" not in kwargs and "resume" not in kwargs


def test_check_dataset_requires_both_splits(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "_annotations.coco.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="valid"):
        train_rfdetr.check_dataset(tmp_path)


def test_max_images_keeps_a_matching_subset(tmp_path):
    _yolox_tree(tmp_path / "coco", shards=("shard_1", "shard_2", "shard_3", "shard_4"))
    prepare(tmp_path / "coco", tmp_path / "rf", copy=True, max_images=2)
    data = json.loads((tmp_path / "rf" / "train" / "_annotations.coco.json").read_text())
    assert len(data["images"]) == 2
    kept = {image["id"] for image in data["images"]}
    assert {a["image_id"] for a in data["annotations"]} == kept


def test_strides_thin_each_split_independently(tmp_path):
    _yolox_tree(tmp_path / "coco", shards=("shard_1", "shard_2", "shard_3", "shard_4"))
    prepare(tmp_path / "coco", tmp_path / "rf", copy=True, train_stride=2, valid_stride=4)
    train = json.loads((tmp_path / "rf" / "train" / "_annotations.coco.json").read_text())
    valid = json.loads((tmp_path / "rf" / "valid" / "_annotations.coco.json").read_text())
    assert [i["id"] for i in train["images"]] == [1, 3]
    assert [i["id"] for i in valid["images"]] == [1]
    assert {a["image_id"] for a in train["annotations"]} == {1, 3}
    with pytest.raises(ConvertError, match="at least 1"):
        prepare(tmp_path / "coco", tmp_path / "rf2", train_stride=0)
