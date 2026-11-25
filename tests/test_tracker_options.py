"""--tracker-param, and the full TrackEval metric set."""
# pylint: disable=missing-function-docstring

import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections, write_tracker
from trackan.data.release import load_release
from trackan.score.track import COUNT_FIELDS, METRIC_FIELDS, format_table, score
from trackan.track.run_tracker import main as track_main
from trackan.track.trackers import tracker_factory


def test_options_override_shared_flags_for_builtin_trackers():
    tracker = tracker_factory("iou", iou_thresh=0.3, options={"iou_thresh": 0.9, "max_age": 4})()
    assert (tracker.iou_thresh, tracker.max_age) == (0.9, 4)


def test_tracker_param_reaches_the_tracker_and_is_reported(tmp_path, capsys):
    release = make_release(tmp_path / "release")
    dets = tmp_path / "dets"
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
        write_detections(dets / f"{chunk.chunk_id}.txt", rows)
    args = ["--release-root", str(release), "--detections", str(dets), "--tracker", "iou"]
    track_main([*args, "--out", str(tmp_path / "t"), "--tracker-param", "max_age=3"])
    assert "options {'max_age': 3}" in capsys.readouterr().out


def test_bad_tracker_param_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit):
        track_main(["--sequence", "a=.", "--detections", ".", "--tracker", "iou", "--out",
                    str(tmp_path), "--tracker-param", "no_equals_sign"])  # fmt: skip


def test_full_metrics_are_all_reported_for_a_perfect_track(tmp_path):
    release = make_release(tmp_path / "release")
    tracks = tmp_path / "tracks"
    for chunk in load_release(release, check=False):
        rows = [
            (f.number, b.track_id, b.x, b.y, b.w, b.h, 1.0) for f in chunk.frames for b in f.boxes
        ]
        write_tracker(tracks / f"{chunk.chunk_id}.txt", rows)
    scores = score(tracks, "validate", [release])
    combined = scores["COMBINED"]
    expected = {f for fields in METRIC_FIELDS.values() for f in fields}
    assert expected <= set(combined)
    assert combined["HOTA"] == combined["IDF1"] == combined["LocA"] == 1.0
    assert combined["IDSW"] == combined["CLR_FP"] == combined["CLR_FN"] == 0
    assert combined["GT_IDs"] == 4 and all(isinstance(combined[f], int) for f in COUNT_FIELDS)
    assert "CLR_FP" in format_table(scores, ("HOTA", "CLR_FP"))
