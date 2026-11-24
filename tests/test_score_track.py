"""Tests for scoring tracker output against ground truth."""
# pylint: disable=missing-function-docstring

import json

import pytest
from _synth_release import make_release

from trackan.data.mot import id_map, write_tracker
from trackan.data.release import load_release
from trackan.score.track import format_table, score


@pytest.fixture(name="release")
def synthetic_release(tmp_path):
    return make_release(tmp_path / "release")


def _gt_as_tracks(release, out, swap_ids=False):
    """Write the ground truth as tracker output; optionally swap the two ids mid-chunk."""
    for chunk in load_release(release, check=False):
        ids = id_map(chunk)
        rows = []
        for frame in chunk.frames:
            for box in frame.boxes:
                track = ids[box.track_id]
                if swap_ids and frame.number > chunk.frame_count // 2:
                    track = 3 - track
                rows.append((frame.number, track, box.x, box.y, box.w, box.h, 1.0))
        write_tracker(out / f"{chunk.chunk_id}.txt", rows)


def test_ground_truth_as_tracks_scores_perfectly(tmp_path, release):
    _gt_as_tracks(release, tmp_path / "tracks")
    scores = score(tmp_path / "tracks", "validate", release_roots=[release])
    for name in ("0101", "0201", "COMBINED"):
        assert scores[name]["HOTA"] == pytest.approx(1.0)
        assert scores[name]["MOTA"] == pytest.approx(1.0)
        assert scores[name]["IDF1"] == pytest.approx(1.0)
        assert scores[name]["IDSW"] == 0


def test_identity_swap_hurts_ids_but_not_detection(tmp_path, release):
    _gt_as_tracks(release, tmp_path / "tracks", swap_ids=True)
    scores = score(tmp_path / "tracks", "validate", release_roots=[release])["COMBINED"]
    assert scores["DetA"] == pytest.approx(1.0)  # boxes are all correct
    assert scores["IDF1"] < 0.8
    assert scores["IDSW"] > 0


def test_json_tracks_are_accepted(tmp_path, release):
    tracks = tmp_path / "tracks"
    records = []
    for chunk in load_release(release, check=False):
        ids = id_map(chunk)
        records += [
            {
                "sequence": chunk.chunk_id,
                "frame": f.number,
                "track_id": ids[b.track_id],
                "bbox": [b.x, b.y, b.w, b.h],
            }
            for f in chunk.frames
            for b in f.boxes
        ]
    tracks.mkdir()
    (tracks / "tracks.json").write_text(json.dumps(records))
    scores = score(tracks, "validate", release_roots=[release])
    assert scores["COMBINED"]["IDF1"] == pytest.approx(1.0)


def test_table_lists_sequences_then_combined(tmp_path, release):
    _gt_as_tracks(release, tmp_path / "tracks")
    table = format_table(score(tmp_path / "tracks", "validate", release_roots=[release]))
    lines = table.splitlines()
    assert lines[0].split()[:2] == ["sequence", "HOTA"]
    assert [line.split()[0] for line in lines[1:]] == ["0101", "0201", "COMBINED"]
