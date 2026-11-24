"""Tests for the detection score (mean F1 over IoU thresholds)."""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.score import detect


def _frame(gt, det):
    return np.asarray(gt, dtype=float).reshape((-1, 4)), np.asarray(det, dtype=float).reshape(
        (-1, 5)
    )


def test_default_thresholds_are_eight_values():
    assert detect.THRESHOLDS == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)


def test_perfect_detections_score_one():
    result = detect.score_frames([_frame([[0, 0, 10, 10]], [[0, 0, 10, 10, 0.9]])])
    assert result["SD"] == 1.0


def test_loose_box_counts_only_at_lenient_thresholds():
    # IoU = 90 / 110 = 0.818: matches for 0.50..0.80 (7 of 8), misses at 0.85
    result = detect.score_frames([_frame([[0, 0, 10, 10]], [[1, 0, 11, 10, 0.9]])])
    assert result["SD"] == pytest.approx(7 / 8)
    assert result["thresholds"]["0.85"]["F1"] == 0.0


def test_one_detection_per_ground_truth():
    # two detections on one fish: one TP and one FP, F1 = 2 / (2 + 1) = 2/3
    frame = _frame([[0, 0, 10, 10]], [[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]])
    assert detect.score_frames([frame], [0.5])["SD"] == pytest.approx(2 / 3)


def test_missed_and_spurious_boxes():
    # 1 TP, 1 FP (far away), 1 FN (second fish): F1 = 2 / (2 + 1 + 1) = 0.5
    frame = _frame(
        [[0, 0, 10, 10], [50, 50, 60, 60]], [[0, 0, 10, 10, 0.9], [100, 100, 110, 110, 0.9]]
    )
    result = detect.score_frames([frame], [0.5])
    assert result["SD"] == pytest.approx(0.5)
    assert result["thresholds"]["0.50"]["recall"] == 0.5


def test_counts_are_pooled_over_frames():
    hit = _frame([[0, 0, 10, 10]], [[0, 0, 10, 10, 0.9]])
    miss = _frame([[0, 0, 10, 10]], [])
    # TP=1, FN=1 over both frames: F1 = 2 / (2 + 0 + 1)
    assert detect.score_frames([hit, miss], [0.5])["SD"] == pytest.approx(2 / 3)


def test_confidence_cutoff_drops_low_scores():
    frame = _frame([[0, 0, 10, 10]], [[0, 0, 10, 10, 0.3]])
    assert detect.score_frames([frame], [0.5], conf=0.5)["SD"] == 0.0
    assert detect.score_frames([frame], [0.5], conf=0.2)["SD"] == 1.0


def test_empty_everything_scores_zero():
    assert detect.score_frames([_frame([], [])], [0.5])["SD"] == 0.0


def test_cli_scores_release_and_writes_json(tmp_path, capsys):
    release = make_release(tmp_path / "release")
    dets = tmp_path / "dets"
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
        write_detections(dets / f"{chunk.chunk_id}.txt", rows)
    out = tmp_path / "detection.json"
    detect.main(
        [
            "--release-root",
            str(release),
            "--detections",
            str(dets),
            "--sweep-conf",
            "--json",
            str(out),
        ]
    )
    saved = json.loads(out.read_text())
    assert saved["SD"] == 1.0
    assert saved["sweep"]["best_SD"] == 1.0
    assert "SD (mean F1 over 8 IoU thresholds) = 1.0000" in capsys.readouterr().out


def test_cli_reports_missing_detections(tmp_path):
    release = make_release(tmp_path / "release")
    (tmp_path / "dets").mkdir()
    with pytest.raises(SystemExit, match="missing detections"):
        detect.main(["--release-root", str(release), "--detections", str(tmp_path / "dets")])


def test_max_sequences_uses_first_chunks_by_id(tmp_path):
    release = make_release(tmp_path / "release")
    dets = tmp_path / "dets"
    first = sorted(load_release(release, check=False), key=lambda c: c.chunk_id)[0]
    rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in first.frames for b in f.boxes]
    write_detections(dets / f"{first.chunk_id}.txt", rows)  # the second chunk has no file
    frames = detect.load_frames([release], "validate", dets, limit=1)
    assert len(frames) == first.frame_count
