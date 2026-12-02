"""CDC 2026 Document 04's worked examples, reproduced with the scoring code."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import id_map, write_tracker
from trackan.data.release import load_release
from trackan.score import detect
from trackan.score.track import score

EPS = 1e-6  # lifts a box's IoU just above the stated value so a threshold equal to it matches


def _three_fish(ious):
    """One frame with three fish 100 px apart; prediction i has IoU ``ious[i]`` with its fish."""
    gt = np.array([[100.0 * i, 0, 100.0 * i + 10, 10] for i in range(3)])
    det = np.array(
        [[100.0 * i, 0, 100.0 * i + 10, 10 / (r + EPS), 0.9] for i, r in enumerate(ious)]
    )
    return gt, det


def test_example_box_that_does_not_match():
    # IoU 0.80, 0.65, 0.30 at tau 0.50: TP 2, FP 1, FN 1
    assert detect.match_frame(*_three_fish([0.80, 0.65, 0.30]), 0.50) == (2, 1, 1)


def test_worked_example_three_fish_two_teams():
    team_a = detect.score_frames([_three_fish([0.55, 0.65, 0.75])])
    team_b = detect.score_frames([_three_fish([0.75, 0.85, 0.95])])
    assert team_a["SD"] == pytest.approx(0.50)
    assert team_b["SD"] == pytest.approx(0.917, abs=5e-4)
    expected_a = [1, 1, 2 / 3, 2 / 3, 1 / 3, 1 / 3, 0, 0]  # F1 per threshold in the table
    expected_b = [1, 1, 1, 1, 1, 1, 2 / 3, 2 / 3]
    for result, expected in ((team_a, expected_a), (team_b, expected_b)):
        got = [result["thresholds"][f"{t:.2f}"]["F1"] for t in detect.THRESHOLDS]
        assert got == pytest.approx(expected)


def test_invalid_boxes_never_match():
    gt = np.array([[0.0, 0, 10, 10]])
    invalid = ([0, 0, 0, 10, 0.9], [0, 0, 10, 0, 0.9], [np.nan, 0, 10, 10, 1], [10, 0, 0, 10, 1])
    for bad in invalid:
        assert detect.match_frame(gt, np.array([bad], dtype=float), 0.5) == (0, 1, 1)


def _tracks(release, out, skip=lambda tid, n: False, swap_after=None, extra_frames=0):
    """Ground truth as tracks, minus ``skip`` boxes; optionally swap ids and add far-off boxes."""
    for chunk in load_release(release, check=False):
        ids = id_map(chunk)
        rows = []
        for frame in chunk.frames:
            for box in frame.boxes:
                tid = ids[box.track_id]
                if skip(tid, frame.number):
                    continue
                if swap_after is not None and frame.number > swap_after:
                    tid = 3 - tid
                rows.append((frame.number, tid, box.x, box.y, box.w, box.h, 1.0))
            if frame.number <= extra_frames:
                rows.append((frame.number, 99, 130.0, 100.0, 10.0, 10.0, 1.0))  # matches no fish
        write_tracker(out / f"{chunk.chunk_id}.txt", rows)


def test_worked_example_identity_switch(tmp_path):
    release = make_release(tmp_path / "release", frames=6)
    _tracks(release, tmp_path / "tracks", swap_after=3)
    combined = score(tmp_path / "tracks", "validate", release_roots=[release])["COMBINED"]
    assert (combined["IDTP"], combined["IDFP"], combined["IDFN"]) == (12, 12, 12)  # 6/6/6 per chunk
    assert combined["IDF1"] == pytest.approx(0.50)


def test_worked_example_missing_detections(tmp_path):
    # Document 04: 40 of 50 frames found -> 80/90. Two fish, 40 of 50 frames each: the same ratio.
    release = make_release(tmp_path / "release", frames=50, chunks=(("01", "01"),))
    _tracks(release, tmp_path / "tracks", skip=lambda tid, n: n > 40)
    combined = score(
        tmp_path / "tracks", "validate", release_roots=[release], bounds_tolerance=None
    )["COMBINED"]
    assert (combined["IDTP"], combined["IDFP"], combined["IDFN"]) == (80, 0, 20)
    assert combined["IDF1"] == pytest.approx(0.889, abs=5e-4)


def test_worked_example_pooling_two_sequences(tmp_path):
    # Sequence 1: IDTP 50, IDFP 5, IDFN 10 (IDF1 0.870). Sequence 2: 180, 20, 20 (0.900).
    one = make_release(tmp_path / "one", frames=30, chunks=(("01", "01"),))
    two = make_release(tmp_path / "two", frames=100, chunks=(("02", "01"),))
    tracks = tmp_path / "tracks"
    _tracks(one, tracks, skip=lambda tid, n: tid == 2 and n > 20, extra_frames=5)
    _tracks(two, tracks, skip=lambda tid, n: n > 90, extra_frames=20)
    scores = score(tracks, "validate", release_roots=[one, two], bounds_tolerance=None)
    first, second, total = scores["0101"], scores["0201"], scores["COMBINED"]
    assert [first[k] for k in ("IDTP", "IDFP", "IDFN")] == [50, 5, 10]
    assert [second[k] for k in ("IDTP", "IDFP", "IDFN")] == [180, 20, 20]
    assert first["IDF1"] == pytest.approx(0.870, abs=5e-4)
    assert second["IDF1"] == pytest.approx(0.900, abs=5e-4)
    assert [total[k] for k in ("IDTP", "IDFP", "IDFN")] == [230, 25, 30]
    assert total["IDF1"] == pytest.approx(0.893, abs=5e-4)  # pooled, not the mean 0.885


def test_boxes_outside_the_image_are_invalid_for_tracking(tmp_path):
    # In a 50-frame chunk the fish drift past the 160 px image edge (right edge > 160.5): fish 5
    # from frame 43 (8 boxes) and fish 9 from frame 36 (15 boxes), so 23 of 100 boxes are invalid.
    release = make_release(tmp_path / "release", frames=50, chunks=(("01", "01"),))
    _tracks(release, tmp_path / "tracks")
    unchecked = score(
        tmp_path / "tracks", "validate", release_roots=[release], bounds_tolerance=None
    )
    assert unchecked["COMBINED"]["IDF1"] == pytest.approx(1.0)
    checked = score(tmp_path / "tracks", "validate", release_roots=[release])["COMBINED"]
    assert (checked["IDTP"], checked["IDFP"], checked["IDFN"]) == (77, 23, 23)
    assert checked["IDF1"] == pytest.approx(0.77)


def test_detections_outside_the_image_are_false_positives(tmp_path):
    gt = np.array([[0.0, 0, 10, 10]])
    det = np.array([[150.0, 0, 170, 10, 0.9], [0, 0, 10, 10, 0.9]])
    assert detect.mask_outside(det, 160, 120, 0.5) == 1
    assert detect.match_frame(gt, det, 0.5) == (1, 1, 0)
