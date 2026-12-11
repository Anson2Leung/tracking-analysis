"""Our scorers against the team's Document 04 scorer (``trackan.score.doc04_reference``).

Both read the same boxes. The detection counts must be equal per chunk and IoU threshold, and
the identity counts equal per chunk, including for invalid, out-of-image and repeated-id boxes.
"""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest
from _synth_release import HEIGHT, WIDTH, make_release

from trackan.data.mot import write_detections, write_tracker
from trackan.data.release import load_release
from trackan.score import detect
from trackan.score.doc04_reference import DetectionScore, F1Counter, sequence_counts
from trackan.score.track import score

SEEDS = range(8)


def _chunks(release):
    return sorted(load_release([release], split="validate", check=False), key=lambda c: c.chunk_id)


def _truth(chunk):
    return [[(b.track_id, np.array([b.x, b.y, b.w, b.h])) for b in f.boxes] for f in chunk.frames]


def _random_boxes(rng, chunk):
    """Per frame, ``(id, x, y, w, h)`` rows: copies and jittered copies of the fish, a few
    omitted, repeated ids, extra boxes, boxes outside the image, empty and non-finite boxes."""
    rows = []
    for frame in chunk.frames:
        for box in frame.boxes:
            if rng.random() < 0.15:
                continue  # missed
            tid = box.track_id if rng.random() > 0.2 else int(rng.integers(1, 4))
            noise = rng.normal(0, 1.0 + 4 * rng.random(), 4)
            x, y, w, h = box.x + noise[0], box.y + noise[1], box.w + noise[2], box.h + noise[3]
            rows.append((frame.number, tid, x, y, max(w, 1.0), max(h, 1.0)))
            if rng.random() < 0.1:  # a repeated id on a jittered copy
                rows.append((frame.number, tid, x + 2.0, y, max(w, 1.0), max(h, 1.0)))
        if rng.random() < 0.3:  # extra boxes: one far away, one cut by an image edge
            rows.append((frame.number, 50, 100.0, 90.0, 15.0, 12.0))
            rows.append((frame.number, 51, WIDTH - 5.0, 40.0, 20.0, 10.0))
        if rng.random() < 0.2:
            rows.append((frame.number, 52, -3.0, 10.0, 12.0, 8.0))  # left of the image
        if rng.random() < 0.1:
            rows.append((frame.number, 53, 20.0, 20.0, 0.0, 9.0))  # no width
        if rng.random() < 0.1:
            rows.append((frame.number, 54, float("nan"), 20.0, 9.0, 9.0))
    return rows


def _by_frame(rows, frames):
    out = {f.number: [] for f in frames}
    for number, tid, x, y, w, h in rows:
        out[number].append((tid, np.array([x, y, w, h])))
    return [out[f.number] for f in frames]


@pytest.mark.parametrize("seed", SEEDS)
def test_identity_counts_equal_per_chunk(tmp_path, seed):
    release = make_release(tmp_path / "release", frames=12)
    rng = np.random.default_rng(seed)
    expected = {}
    for chunk in _chunks(release):
        rows = _random_boxes(rng, chunk)
        write_tracker(tmp_path / "tracks" / f"{chunk.chunk_id}.txt", [(*r, 1.0) for r in rows])
        expected[chunk.chunk_id] = sequence_counts(
            _by_frame(rows, chunk.frames), _truth(chunk), float(WIDTH), float(HEIGHT)
        )
    ours = score(tmp_path / "tracks", "validate", release_roots=[release])
    for name, counts in expected.items():
        assert tuple(ours[name][k] for k in ("IDTP", "IDFP", "IDFN")) == counts, name


@pytest.mark.parametrize("seed", SEEDS)
def test_detection_counts_equal_per_chunk(tmp_path, seed):
    release = make_release(tmp_path / "release", frames=12)
    rng = np.random.default_rng(100 + seed)
    reference = {}
    for chunk in _chunks(release):
        rows = _random_boxes(rng, chunk)
        write_detections(
            tmp_path / "dets" / f"{chunk.chunk_id}.txt", [(r[0], *r[2:], 0.9) for r in rows]
        )
        counter = DetectionScore()
        for pred, truth in zip(_by_frame(rows, chunk.frames), _truth(chunk), strict=True):
            boxes = np.array([b for _, b in pred]).reshape(-1, 4)
            gt = np.array([b for _, b in truth]).reshape(-1, 4)
            counter.add(boxes, gt, float(WIDTH), float(HEIGHT))
        reference[chunk.chunk_id] = counter.counter
    sequences = detect.load_sequences([release], "validate", tmp_path / "dets")
    for name, frames in sequences.items():
        ours = detect.sweep_counts(frames, detect.THRESHOLDS, [0.0])[0]  # (threshold, 3)
        ref = reference[name]
        assert ours[:, 0].tolist() == ref.tp.tolist(), name
        assert ours[:, 1].tolist() == ref.fp.tolist(), name
        assert ours[:, 2].tolist() == ref.fn.tolist(), name


def _release_with_a_fish_past_the_edge(root):
    """Fish 5 is 0.3 px past the right image edge in every frame (its labels stick out)."""
    release = make_release(root, frames=3, chunks=(("01", "01"),))
    path = release / "validate" / "0101" / "annotations.json"
    records = json.loads(path.read_text())
    for record in records:
        if record["track_id"] == 5:
            record["bbox"]["x"] = WIDTH - 24.0 + 0.3
    path.write_text(json.dumps(records))
    return release


def test_tracks_sticking_out_of_the_image_are_invalid_in_both(tmp_path):
    release = _release_with_a_fish_past_the_edge(tmp_path / "release")
    chunk = _chunks(release)[0]
    rows = [(f.number, b.track_id, b.x, b.y, b.w, b.h) for f in chunk.frames for b in f.boxes]
    write_tracker(tmp_path / "tracks" / "0101.txt", [(*r, 1.0) for r in rows])
    ours = score(tmp_path / "tracks", "validate", release_roots=[release])["0101"]
    ref = sequence_counts(_by_frame(rows, chunk.frames), _truth(chunk), float(WIDTH), float(HEIGHT))
    # fish 9 is credited in 3 frames; fish 5's 3 boxes are invalid, so also 3 false positives
    assert (ours["IDTP"], ours["IDFP"], ours["IDFN"]) == ref == (3, 3, 3)


def test_detections_sticking_out_of_the_image_are_invalid_in_both(tmp_path):
    release = _release_with_a_fish_past_the_edge(tmp_path / "release")
    chunk = _chunks(release)[0]
    rows = [(f.number, b.track_id, b.x, b.y, b.w, b.h) for f in chunk.frames for b in f.boxes]
    write_detections(tmp_path / "dets" / "0101.txt", [(r[0], *r[2:], 0.9) for r in rows])
    counter = DetectionScore()
    for pred, truth in zip(_by_frame(rows, chunk.frames), _truth(chunk), strict=True):
        counter.add(np.array([b for _, b in pred]), np.array([b for _, b in truth]), WIDTH, HEIGHT)
    frames = detect.load_sequences([release], "validate", tmp_path / "dets")["0101"]
    ours = detect.sweep_counts(frames, detect.THRESHOLDS, [0.0])[0]
    assert ours[:, 0].tolist() == counter.counter.tp.tolist() == [3.0] * 8
    assert ours[:, 1].tolist() == counter.counter.fp.tolist() == [3.0] * 8
    assert ours[:, 2].tolist() == counter.counter.fn.tolist() == [3.0] * 8


def test_iou_exactly_at_the_threshold_detection_agrees():
    # Boxes whose IoU is 0.5 mathematically but 0.49999999999999994 in floating point.
    gt = np.array([[0.0, 0.0, 0.1, 0.5]])
    det = np.array([[0.0, 0.0, 0.05, 0.5, 0.9]])
    counter = F1Counter()
    counter.add(det[:, :4], gt)
    ours = detect.sweep_counts([(gt, det)], detect.THRESHOLDS, [0.0])[0]
    assert ours[:, 0].tolist() == counter.tp.tolist() == [0.0] * 8
