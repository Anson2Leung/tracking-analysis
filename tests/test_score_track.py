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


def test_combined_idf1_pools_counts_over_sequences(tmp_path, release):
    # combined IDF1 comes from the summed IDTP/IDFN/IDFP, not a mean of per-chunk IDF1
    _gt_as_tracks(release, tmp_path / "tracks", swap_ids=True)
    scores = score(tmp_path / "tracks", "validate", release_roots=[release])
    total = scores["COMBINED"]
    pooled = 2 * total["IDTP"] / (2 * total["IDTP"] + total["IDFN"] + total["IDFP"])
    assert total["IDF1"] == pytest.approx(pooled)
    assert total["IDTP"] == sum(v["IDTP"] for k, v in scores.items() if k != "COMBINED")


def _append_row(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")


def test_invalid_boxes_count_as_false_positives(tmp_path, release):
    tracks = tmp_path / "tracks"
    _gt_as_tracks(release, tracks)
    clean = score(tracks, "validate", release_roots=[release])
    _append_row(tracks / "0101.txt", "1,77,10,10,0,5,1.0,-1,-1,-1")  # zero width
    _append_row(tracks / "0101.txt", "1,78,nan,10,5,5,1.0,-1,-1,-1")  # not finite
    scores = score(tracks, "validate", release_roots=[release])
    assert scores["0101"]["CLR_FP"] == clean["0101"]["CLR_FP"] + 2
    assert scores["0101"]["IDFP"] == clean["0101"]["IDFP"] + 2
    assert scores["0101"]["IDF1"] < 1.0
    assert scores["0201"]["IDF1"] == pytest.approx(1.0)  # other chunks are untouched
    assert scores["COMBINED"]["IDFP"] == clean["COMBINED"]["IDFP"] + 2


def test_repeated_track_id_in_a_frame_counts_as_identity_false_positive(tmp_path, release):
    tracks = tmp_path / "tracks"
    _gt_as_tracks(release, tracks)
    clean = score(tracks, "validate", release_roots=[release])
    first = (tracks / "0101.txt").read_text(encoding="utf-8").splitlines()[0]
    _append_row(tracks / "0101.txt", first)  # same frame, same id, same box
    scores = score(tracks, "validate", release_roots=[release])
    assert scores["0101"]["IDFP"] == 1
    assert scores["0101"]["IDTP"] == clean["0101"]["IDTP"]


def test_duplicate_track_id_keeps_the_box_that_matches_ground_truth(tmp_path):
    from trackan.score.track import drop_invalid_rows

    data = tmp_path / "data"
    data.mkdir()
    gt = tmp_path / "gt.txt"
    gt.write_text("1,5,10,10,20,20,1,1,1\n", encoding="utf-8")
    wrong, right = "1,3,100,100,20,20,1,-1,-1,-1", "1,3,10,10,20,20,1,-1,-1,-1"
    (data / "a.txt").write_text(f"{wrong}\n{right}\n", encoding="utf-8")

    assert drop_invalid_rows(data, gt_files={"a": gt}) == {"a": 1}
    assert (data / "a.txt").read_text(encoding="utf-8") == f"{right}\n"

    (data / "a.txt").write_text(f"{wrong}\n{right}\n", encoding="utf-8")
    assert drop_invalid_rows(data) == {"a": 1}
    assert (data / "a.txt").read_text(encoding="utf-8") == f"{wrong}\n"
