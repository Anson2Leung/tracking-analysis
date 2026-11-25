"""The loader reads releases with an `extra` split and chunks that have no annotations.json."""
# pylint: disable=missing-function-docstring

import json
import shutil

import pytest
from _synth_release import make_release

from trackan.data.release import DatasetError, load_release
from trackan.score import detect
from trackan.score.track import ScoreError, score
from trackan.track.sequences import release_chunks


@pytest.fixture(name="release")
def release_with_extra(tmp_path):
    """Two labeled validate chunks, plus an `extra` chunk with and one without annotations."""
    root = make_release(tmp_path / "release")
    extra = make_release(tmp_path / "extra_src", chunks=(("03", "01"), ("04", "01")), frames=6)
    manifest = json.loads((root / "manifest.json").read_text())
    other = json.loads((extra / "manifest.json").read_text())
    for entry in other["chunks"]:
        entry["split"] = "extra"
        entry.pop("wave")  # the supplement entries may not name a wave
        entry["path"] = f"supplement/public/{entry['chunk_id']}"
        shutil.copytree(extra / "validate" / entry["chunk_id"], root / entry["path"])
        manifest["chunks"].append(entry)
    (root / "supplement/public/0401/annotations.json").unlink()  # unlabeled or empty chunk
    manifest["release_id"] = "wave_test"
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_default_still_fails_on_missing_annotations(release):
    with pytest.raises(DatasetError, match="missing"):
        load_release(release, split="extra", check=False)


def test_skip_leaves_out_chunks_without_annotations(release):
    with pytest.warns(UserWarning, match="skipped 1 of 2"):
        chunks = load_release(release, split="extra", check=False, missing_annotations="skip")
    assert [c.chunk_id for c in chunks] == ["0301"]
    assert chunks[0].wave == "wave_test"  # falls back to the manifest's release id


def test_empty_loads_them_without_boxes(release):
    chunks = load_release(release, split="extra", check=False, missing_annotations="empty")
    assert [c.chunk_id for c in chunks] == ["0301", "0401"]
    assert not any(f.boxes for f in chunks[1].frames)


def test_release_chunks_skip_matches_the_scorers(release):
    names = [n for n, _ in release_chunks([release], "extra", missing_annotations="skip")]
    assert names == ["0301"]
    names = [n for n, _ in release_chunks([release], "extra", missing_annotations="error")]
    assert names == ["0301", "0401"]


def test_detection_score_ignores_skipped_chunks(release, tmp_path):
    from trackan.data.mot import write_detections

    dets = tmp_path / "dets"
    (chunk,) = load_release(release, split="extra", check=False, missing_annotations="skip")
    rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
    write_detections(dets / "0301.txt", rows)  # no file for the skipped chunk, and none needed
    frames = detect.load_frames([release], "extra", dets)
    assert len(frames) == 6
    assert detect.score_frames(frames)["SD"] == 1.0


def test_track_score_leaves_out_chunks_that_are_too_short(release, tmp_path):
    from trackan.data.mot import write_tracker

    tracks = tmp_path / "tracks"
    (chunk,) = load_release(release, split="extra", check=False, missing_annotations="skip")
    rows = [(f.number, b.track_id, b.x, b.y, b.w, b.h, 1.0) for f in chunk.frames for b in f.boxes]
    write_tracker(tracks / "0301.txt", rows)
    assert score(tracks, "extra", [release])["COMBINED"]["IDF1"] == 1.0
    with pytest.raises(ScoreError, match="no chunks"):
        score(tracks, "extra", [release], min_frames=100)
