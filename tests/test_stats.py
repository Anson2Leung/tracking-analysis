"""Tests for the dataset stats report, on a hand-made dataset and the synthetic example."""
# pylint: disable=missing-function-docstring

import json
from pathlib import Path

import numpy as np
import pytest

from trackan.data.release import Box, Chunk, Frame, load_release
from trackan.data.stats import (
    PLOTS,
    counts,
    iou,
    motion,
    overlap_share,
    size_buckets,
    write_report,
)

DEMO = Path("data/demo_001/participants")
N = 25


def _chunk(cid, video, tracks):
    """Chunk of N frames; tracks maps track_id to (side, x(t), y) with t = 0..N-1."""
    frames = []
    for t in range(N):
        boxes = [
            Box(tid, x(t) - side / 2, y - side / 2, side, side)
            for tid, (side, x, y) in tracks.items()
        ]
        frames.append(Frame(t + 1, Path(f"{cid}{t + 1:04d}.jpg"), t, 1000, 800, boxes))
    return Chunk(cid, f"rec{video}", video, 1, "train", "w1", sorted(tracks), frames)


@pytest.fixture(name="hand")
def hand_made():
    """A: one 20 px fish at 2 px/frame. B: a 32 px fish with x = t^2 and a still 96 px fish."""
    a = _chunk("0101", 1, {7: (20, lambda t: 100 + 2 * t, 100)})
    b = _chunk("0201", 2, {3: (32, lambda t: 100 + t * t, 100), 9: (96, lambda t: 900, 600)})
    return [a, b]


def test_counts(hand):
    assert counts(hand) == {
        "videos": 2,
        "chunks": 2,
        "frames": 2 * N,
        "tracks": 3,
        "boxes": 3 * N,
        "windows": 2 * (N - 19),
    }


def test_size_buckets_split_at_32_and_96_squared(hand):
    # 20^2 = 400 is small, 32^2 = 1024 is the first medium area, 96^2 = 9216 the first large one
    boxes = [b for c in hand for f in c.frames for b in f.boxes]
    assert size_buckets(boxes) == pytest.approx({"small": 1 / 3, "medium": 1 / 3, "large": 1 / 3})


def test_constant_velocity_error_by_hand(hand):
    a, b = hand
    m = motion([a])
    # constant speed: velocity guess is exact, position guess is off by 2k
    assert np.allclose(m["cv_err_1"], 0) and np.allclose(m["cv_err_10"], 0)
    assert np.allclose(m["cp_err_1"], 2) and np.allclose(m["cp_err_10"], 20)
    assert np.allclose(m["step_px"], 2) and np.allclose(m["step_rel"], 2 / 20)
    m = motion([b])
    # x = t^2: guess t^2 + k(2t - 1), truth (t + k)^2, error k^2 + k; the still fish adds zeros
    assert sorted(set(np.round(m["cv_err_1"], 9))) == [0, 2]
    assert sorted(set(np.round(m["cv_err_10"], 9))) == [0, 110]
    assert len(m["cv_err_10"]) == 2 * (N - 11)


def test_iou_and_overlap(hand):
    assert iou(Box(1, 0, 0, 10, 10), Box(2, 5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert overlap_share(hand) == 0
    a = hand[0]
    a.frames[0].boxes.append(Box(8, a.frames[0].boxes[0].x + 1, 90, 20, 20))
    assert overlap_share([a]) == pytest.approx(1 / N)


@pytest.mark.skipif(not DEMO.is_dir(), reason="run scripts/build_synthetic.sh")
def test_synthetic_counts_match_manifest(tmp_path):
    manifest = json.loads((DEMO / "manifest.json").read_text())
    chunks = load_release(DEMO)
    for split, want in manifest["split_counts"].items():
        got = counts([c for c in chunks if c.split == split])
        assert got["chunks"] == want["chunks"]
        assert got["frames"] == want["frames"]
        assert got["windows"] == want["prediction_windows_10_10_stride_1"]
    text = write_report([DEMO], tmp_path).read_text()
    assert "MISMATCH" not in text
    assert text.count(": match") == len(manifest["split_counts"])
    assert all((tmp_path / f"{name}.png").is_file() for name in PLOTS)
