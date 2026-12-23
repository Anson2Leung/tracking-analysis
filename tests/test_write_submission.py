"""Tests for the CDC tracking submission writer."""
# pylint: disable=missing-function-docstring

import json

import pytest
from _synth_release import WIDTH, make_release

from trackan.data.mot import write_tracker
from trackan.data.release import load_release
from trackan.track.write_submission import main


def test_writes_one_document02_file_per_chunk(tmp_path):
    release = make_release(tmp_path / "release", split="test")
    tracks, out = tmp_path / "tracks", tmp_path / "out"
    for chunk in load_release(release, check=False):
        rows = [(1, 7, 10.4, 19.6, 24.0, 16.0, 0.9), (2, 7, WIDTH - 10, 20.0, 24.0, 16.0, 0.9)]
        write_tracker(tracks / f"{chunk.chunk_id}.txt", rows)
    main(["--release-root", str(release), "--tracks", str(tracks), "--out", str(out)])

    assert sorted(p.name for p in out.iterdir()) == ["0101.json", "0201.json"]
    first, second = json.loads((out / "0101.json").read_text(encoding="utf-8"))
    assert first == {
        "image": "01011001.jpg",
        "class_id": 0,
        "track_id": 10100001,
        "bbox": {"x": 10, "y": 20, "width": 24, "height": 16},
        "center": {"x": 22.0, "y": 28.0},
    }
    assert second["bbox"]["width"] == 10  # clipped to the image
    assert all(type(v) is int for v in first["bbox"].values())  # whole pixels
    other = json.loads((out / "0201.json").read_text(encoding="utf-8"))
    assert other[0]["track_id"] == 20100001  # ids are never shared between chunks


def test_missing_track_file_writes_nothing(tmp_path):
    release = make_release(tmp_path / "release", split="test")
    tracks, out = tmp_path / "tracks", tmp_path / "out"
    write_tracker(tracks / "0101.txt", [(1, 1, 0, 0, 5, 5, 1.0)])
    with pytest.raises(SystemExit, match="no track file"):
        main(["--release-root", str(release), "--tracks", str(tracks), "--out", str(out)])
    assert not out.exists()
