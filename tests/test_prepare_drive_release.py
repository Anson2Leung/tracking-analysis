"""Tests for the FishTrack23 shard -> YOLOX COCO preparation."""
# pylint: disable=missing-function-docstring

import json
import os

import pytest
from PIL import Image

import trackan.track.baseline.prepare_drive_release as mod
from trackan.data.coco import ConvertError
from trackan.track.baseline.prepare_drive_release import prepare


def _make_shard(root, shard, chunks):
    """chunks: list of (split, video 'VV', chunk 'CC')."""
    entries = []
    for split, vv, cc in chunks:
        stem = f"{vv}{cc}"
        folder = root / f"shard_{shard}" / split / stem
        (folder / "images").mkdir(parents=True)
        frames, records = [], []
        for n in (1, 2):
            name = f"{stem}{1000 + n:04d}.jpg"
            Image.new("RGB", (64, 48)).save(folder / "images" / name)
            frames.append({"number": n, "image": name, "source_number": n})
            records.append(
                {
                    "image": name,
                    "track_id": 1,
                    "bbox": {"x": 4.0, "y": 6.0, "width": 10.0, "height": 8.0},
                    "center": {"x": 9.0, "y": 10.0},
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
                "track_ids": [1],
                "frame_count": 2,
                "frames": frames,
                "path": f"{split}/{stem}",
            }
        )
    (root / f"shard_{shard}" / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "fps": 30, "chunks": entries})
    )


def test_merges_shards_into_yolox_layout(tmp_path):
    data = tmp_path / "data"
    _make_shard(data, 1, [("train", "01", "01")])
    _make_shard(data, 2, [("train", "02", "01"), ("validate", "03", "01")])
    out = tmp_path / "coco"
    written = prepare(data, out)

    train = json.loads(written["train"].read_text())
    val = json.loads(written["validate"].read_text())
    assert (len(train["images"]), len(train["annotations"])) == (4, 4)
    assert (len(val["images"]), len(val["annotations"])) == (2, 2)
    assert train["categories"][0]["name"] == "fish"
    for im in train["images"]:
        assert (out / "train2017" / im["file_name"]).exists()
    for im in val["images"]:
        assert (out / "val2017" / im["file_name"]).exists()
    assert (out / "annotations" / "instances_val2017.json").is_file()


def test_refuses_non_empty_output(tmp_path):
    data = tmp_path / "data"
    _make_shard(data, 1, [("train", "01", "01"), ("validate", "02", "01")])
    out = tmp_path / "coco"
    out.mkdir()
    (out / "x").write_text("")
    with pytest.raises(ConvertError, match="not empty"):
        prepare(data, out)


def test_requires_validation_split(tmp_path):
    data = tmp_path / "data"
    _make_shard(data, 1, [("train", "01", "01")])
    with pytest.raises(ConvertError, match="validate"):
        prepare(data, tmp_path / "coco")


def test_same_chunk_id_in_two_shards_gets_distinct_ids_and_files(tmp_path):
    data = tmp_path / "data"
    _make_shard(data, 1, [("train", "01", "01"), ("validate", "02", "01")])
    _make_shard(data, 2, [("train", "01", "01")])  # same chunk id and filenames as shard 1
    out = tmp_path / "coco"
    written = prepare(data, out)
    train = json.loads(written["train"].read_text())
    assert len(train["images"]) == 4
    ids = [im["id"] for im in train["images"]]
    assert len(set(ids)) == 4
    assert [a["id"] for a in train["annotations"]] == [1, 2, 3, 4]
    assert {a["image_id"] for a in train["annotations"]} == set(ids)
    assert {im["shard"] for im in train["images"]} == {"shard_1", "shard_2"}
    for im in train["images"]:
        assert im["file_name"].startswith(im["shard"] + "/")
        assert (out / "train2017" / im["file_name"]).exists()


def _count_loads(monkeypatch):
    calls = []
    real = mod.load_release

    def spy(root, *args, **kwargs):
        calls.append(root.name)
        return real(root, *args, **kwargs)

    monkeypatch.setattr(mod, "load_release", spy)
    return calls


def test_cache_skips_finished_shards_on_rerun(tmp_path, monkeypatch):
    data, cache = tmp_path / "data", tmp_path / "cache"
    _make_shard(data, 1, [("train", "01", "01")])
    _make_shard(data, 2, [("validate", "02", "01")])
    calls = _count_loads(monkeypatch)
    first = prepare(data, tmp_path / "a", cache_dir=cache)
    assert calls == ["shard_1", "shard_2"]
    second = prepare(data, tmp_path / "b", cache_dir=cache)
    assert calls == ["shard_1", "shard_2"]  # nothing reloaded
    for split in first:
        assert first[split].read_text() == second[split].read_text().replace("/b/", "/a/")


def test_cache_invalidated_when_manifest_changes(tmp_path, monkeypatch):
    data, cache = tmp_path / "data", tmp_path / "cache"
    _make_shard(data, 1, [("train", "01", "01"), ("validate", "02", "01")])
    calls = _count_loads(monkeypatch)
    prepare(data, tmp_path / "a", cache_dir=cache)
    manifest = data / "shard_1" / "manifest.json"
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    prepare(data, tmp_path / "b", cache_dir=cache)
    assert calls == ["shard_1", "shard_1"]


def test_unchecked_cache_does_not_serve_checked_run(tmp_path, monkeypatch):
    data, cache = tmp_path / "data", tmp_path / "cache"
    _make_shard(data, 1, [("train", "01", "01"), ("validate", "02", "01")])
    calls = _count_loads(monkeypatch)
    prepare(data, tmp_path / "a", check=False, cache_dir=cache)
    prepare(data, tmp_path / "b", check=True, cache_dir=cache)
    prepare(data, tmp_path / "c", check=False, cache_dir=cache)  # validated cache serves this
    assert calls == ["shard_1", "shard_1"]
