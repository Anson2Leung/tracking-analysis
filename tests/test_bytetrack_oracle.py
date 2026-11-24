"""Ground-truth-box sanity check for the loader, ByteTrack, MOT writer and TrackEval."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from trackan.data.mot import convert, read_id_map, read_mot, split_dir, write_tracker
from trackan.data.release import load_release
from trackan.score.track import evaluate

DEMO_ROOT = Path(os.environ.get("TRACKAN_SYNTHETIC_ROOT", "data/demo_001/participants"))
REAL_ROOT = os.environ.get("TRACKAN_REAL_VALIDATE_ROOT")


def _trackeval():
    """Import pinned TrackEval with NumPy aliases it still expects."""
    for name, alias in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, alias)
    return pytest.importorskip("trackeval")


def _bytetrack():
    """Import the selected tracker, skipping when its external checkout is absent."""
    return pytest.importorskip("yolox.tracker.byte_tracker").BYTETracker


def _run_ground_truth(chunk, tracker_class):
    """Pass each loader frame's boxes, in their given order, as perfect detections."""
    tracker = tracker_class(
        SimpleNamespace(track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False),
        frame_rate=30,
    )
    rows = []
    for frame in chunk.frames:
        # ByteTrack's input is xyxy plus confidence; use the loader's box order unchanged.
        detections = np.asarray(
            [(box.x, box.y, box.x + box.w, box.y + box.h, 1.0) for box in frame.boxes],
            dtype=float,
        ).reshape((-1, 5))
        tracked = tracker.update(
            detections, [frame.height, frame.width], [frame.height, frame.width]
        )
        rows.extend(
            (frame.number, int(target.track_id), *map(float, target.tlwh), float(target.score))
            for target in tracked
            if target.track_id >= 0
        )
    return rows


def _assert_fixed_fish_and_id_mapping(chunk, tracker_file, seq_dir):
    """Require one stable tracker ID per official fish on every frame."""
    tracker_frames = read_mot(tracker_file)
    gt_frames = read_mot(seq_dir / "gt" / "gt.txt")
    mot_to_official = read_id_map(seq_dir / "gt" / "id_map.json")
    assert sorted(tracker_frames) == list(range(1, chunk.frame_count + 1))

    tracker_to_official = {}
    official_to_tracker = {}
    expected = set(chunk.track_ids)
    for frame_number in range(1, chunk.frame_count + 1):
        predicted = tracker_frames[frame_number]
        ground_truth = gt_frames[frame_number]
        assert len(predicted) == len(ground_truth) == len(expected)
        iou = np.zeros((len(predicted), len(ground_truth)))
        for i, p in enumerate(predicted):
            for j, g in enumerate(ground_truth):
                ix1, iy1 = max(p.x, g.x), max(p.y, g.y)
                ix2 = min(p.x + p.w, g.x + g.w)
                iy2 = min(p.y + p.h, g.y + g.h)
                intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = p.w * p.h + g.w * g.h - intersection
                iou[i, j] = intersection / union
        rows, cols = linear_sum_assignment(1.0 - iou)
        assert np.all(iou[rows, cols] >= 0.99), f"box mismatch in {chunk.chunk_id}:{frame_number}"
        for i, j in zip(rows, cols, strict=True):
            predicted_id = predicted[i].track_id
            official_id = mot_to_official[ground_truth[j].track_id]
            assert official_id in expected
            assert tracker_to_official.setdefault(predicted_id, official_id) == official_id
            assert official_to_tracker.setdefault(official_id, predicted_id) == predicted_id

    assert set(tracker_to_official.values()) == expected
    assert set(official_to_tracker) == expected


@pytest.mark.parametrize(
    ("release_root", "required"),
    [
        (DEMO_ROOT, False),
        (Path(REAL_ROOT) if REAL_ROOT else None, True),
    ],
    ids=("synthetic", "real-validate"),
)
def test_ground_truth_boxes_through_bytetrack_and_trackeval(tmp_path, release_root, required):
    """Check frame order, per-chunk identities, MOT output and near-perfect HOTA."""
    if release_root is None or not release_root.is_dir():
        if required:
            pytest.skip("set TRACKAN_REAL_VALIDATE_ROOT to the local participants release path")
        pytest.skip("run scripts/build_synthetic.sh to build the synthetic example")

    _trackeval()  # skip when TrackEval is not installed
    tracker_class = _bytetrack()
    chunks = load_release(release_root, split="validate")
    assert chunks
    gt_root = convert(chunks, tmp_path / "mot")
    trackers_root = tmp_path / "trackers" / "mot_challenge"

    for chunk in chunks:
        rows = _run_ground_truth(chunk, tracker_class)
        tracker_file = write_tracker(
            trackers_root / "CDC-validate" / "gt_box_bytetrack" / "data" / f"{chunk.chunk_id}.txt",
            rows,
        )
        seq_dir = split_dir(gt_root, "validate") / chunk.chunk_id
        _assert_fixed_fish_and_id_mapping(chunk, tracker_file, seq_dir)

    scores = evaluate(gt_root, trackers_root, "gt_box_bytetrack", "validate")
    for chunk in chunks:
        result = scores[chunk.chunk_id]
        assert result["HOTA"] >= 0.99
        assert result["MOTA"] >= 0.99
        assert result["IDF1"] >= 0.99
