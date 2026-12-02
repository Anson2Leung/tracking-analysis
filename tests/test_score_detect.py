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


def _random_frames(seed=0, frames=30):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(frames):
        n_gt = int(rng.integers(0, 6))
        gt = rng.uniform(0, 100, (n_gt, 2))
        gt = np.hstack([gt, gt + rng.uniform(8, 30, (n_gt, 2))])
        n_det = int(rng.integers(0, 9))
        det = []
        for _ in range(n_det):
            if n_gt and rng.random() < 0.7:  # a noisy copy of a real box
                box = gt[int(rng.integers(0, n_gt))] + rng.normal(0, 3, 4)
            else:
                xy = rng.uniform(0, 100, 2)
                box = np.concatenate([xy, xy + rng.uniform(8, 30, 2)])
            det.append([*box, round(float(rng.uniform(0, 1)), 2)])  # rounded: ties on purpose
        out.append((gt, np.asarray(det, dtype=float).reshape((-1, 5))))
    return out


def test_sweep_matches_scoring_each_cutoff_separately():
    frames = _random_frames()
    confs = [0.0, 0.1, 0.35, 0.5, 0.9]
    sweep = detect.sweep_counts(frames, detect.THRESHOLDS, confs)
    for ci, conf in enumerate(confs):
        kept = [(gt, det[det[:, 4] >= conf]) for gt, det in frames]  # the slow, direct way
        for ti, tau in enumerate(detect.THRESHOLDS):
            direct = np.sum([detect.match_frame(gt, det, tau) for gt, det in kept], axis=0)
            assert sweep[ci, ti].tolist() == direct.tolist(), (conf, tau)


def test_score_frames_agrees_with_the_sweep():
    frames = _random_frames(seed=1)
    result = detect.score_frames(frames, conf=0.4)
    counts = detect.sweep_counts(frames, detect.THRESHOLDS, [0.4])[0]
    assert result["thresholds"]["0.50"]["TP"] == counts[0, 0]


def test_optimal_matching_beats_greedy_on_contested_ground_truth():
    # det 0 prefers gt 0 (0.9) but also fits gt 1 (0.6); det 1 fits only gt 0 (0.7).
    # Greedy would give det 0 -> gt 0 and leave det 1 unmatched (1 match); optimal gives 2.
    ious = np.array([[0.9, 0.6], [0.7, 0.0]])
    assert detect.optimal_matches(ious, 0.5) == 2


def test_matching_maximizes_matches_before_total_iou():
    # one pairing has a higher IoU sum (0.95 + 0.0) but only one match; the other has two
    ious = np.array([[0.95, 0.5], [0.5, 0.0]])
    assert detect.optimal_matches(ious, 0.5) == 2


def test_optimal_matches_handles_empty_and_below_threshold():
    assert detect.optimal_matches(np.zeros((0, 3)), 0.5) == 0
    assert detect.optimal_matches(np.array([[0.4]]), 0.5) == 0


def test_conf_from_freezes_the_cutoff_of_another_run(tmp_path):
    release = make_release(tmp_path / "release")
    dets = tmp_path / "dets"
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.7) for f in chunk.frames for b in f.boxes]
        write_detections(dets / f"{chunk.chunk_id}.txt", rows)
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"conf": 0.5, "sweep": {"best_conf": 0.9}}))
    out = tmp_path / "out.json"
    args = ["--release-root", str(release), "--detections", str(dets), "--json", str(out)]
    detect.main([*args, "--conf-from", str(source)])
    saved = json.loads(out.read_text())
    assert saved["conf"] == 0.9  # frozen at the other run's best cut-off, above every score
    assert saved["SD"] == 0.0
    assert saved["conf_from"] == str(source)
    assert detect.frozen_conf(source) == 0.9
    source.write_text(json.dumps({"conf": 0.4}))
    assert detect.frozen_conf(source) == 0.4
