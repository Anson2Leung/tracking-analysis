"""Tests for the swappable tracker registry and the built-in IoU tracker."""
# pylint: disable=missing-function-docstring

import sys
import types

import numpy as np
import pytest
from _synth_release import make_release
from PIL import Image

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.track.run_tracker import main as track_main
from trackan.track.trackers import IouTracker, crops, track_sequence, tracker_factory


def _frame(offset):
    """Two well separated boxes moving right, as x1, y1, x2, y2, score."""
    return np.array(
        [[10 + offset, 20, 34 + offset, 36, 0.9], [30 + offset, 80, 54 + offset, 96, 0.8]]
    )


def test_iou_tracker_keeps_ids_on_moving_boxes():
    tracker = IouTracker()
    ids = []
    for n in range(8):
        targets = tracker.update(_frame(3 * n), [120, 160], [120, 160])
        ids.append({round(t.tlwh[1]): t.track_id for t in targets})
    assert all(frame == ids[0] for frame in ids)
    assert sorted(ids[0].values()) == [1, 2]


def test_iou_tracker_reports_tlwh_and_drops_stale_tracks():
    tracker = IouTracker(max_age=1)
    first = tracker.update(_frame(0), [120, 160], [120, 160])
    assert tuple(first[0].tlwh) == (10, 20, 24, 16)
    tracker.update(np.empty((0, 5)), [120, 160], [120, 160])
    tracker.update(np.empty((0, 5)), [120, 160], [120, 160])  # missed > max_age: dropped
    again = tracker.update(_frame(0), [120, 160], [120, 160])
    assert {t.track_id for t in again} == {3, 4}  # fresh ids, not the old ones


def test_iou_tracker_rescales_boxes_like_bytetrack():
    tracker = IouTracker()
    # boxes expressed in a model input half the image size
    (target,) = tracker.update(np.array([[5, 10, 17, 18, 0.9]]), [120, 160], [60, 80])
    assert tuple(target.tlwh) == (10, 20, 24, 16)


def test_unknown_tracker_is_rejected():
    with pytest.raises(ValueError, match="unknown tracker"):
        tracker_factory("nonsense")


def test_module_factory_plugs_in_a_custom_tracker(monkeypatch):
    module = types.ModuleType("fake_tracker_module")

    class Constant:
        def update(self, detections, image_hw, model_hw):
            return []

    module.make = lambda fps, **params: Constant()
    monkeypatch.setitem(sys.modules, "fake_tracker_module", module)
    build = tracker_factory("fake_tracker_module:make", fps=25, iou_thresh=0.5)
    assert isinstance(build(), Constant)
    assert build() is not build()  # a fresh tracker per call
    with pytest.raises(ValueError, match="cannot load tracker"):
        tracker_factory("fake_tracker_module:missing")


class _Recorder:
    """Records what update() is given; ``needs_frames`` is set per instance."""

    def __init__(self, needs_frames):
        if needs_frames:
            self.needs_frames = True
        self.calls = []

    def update(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return []


def _images(tmp_path, colors, size=(16, 12)):
    paths = []
    for n, color in enumerate(colors):
        paths.append(tmp_path / f"{n}.png")
        Image.new("RGB", size, color).save(paths[-1])
    return paths


def _predict(_path):
    return None, {"height": 12, "width": 16}


def test_opted_in_tracker_gets_each_frame_in_bgr(tmp_path):
    paths = _images(tmp_path, [(255, 0, 0), (0, 0, 255)])
    tracker = _Recorder(needs_frames=True)
    track_sequence(paths, _predict, tracker, (12, 16))
    first, second = (kwargs["image"] for _, kwargs in tracker.calls)
    assert first.shape == (12, 16, 3) and first.dtype == np.uint8
    assert first[0, 0].tolist() == [0, 0, 255]  # red is the last channel
    assert second[0, 0].tolist() == [255, 0, 0]


def test_other_trackers_are_called_as_before_and_no_frame_is_read(tmp_path):
    tracker = _Recorder(needs_frames=False)
    track_sequence([tmp_path / "missing.png"], _predict, tracker, (12, 16))
    ((args, kwargs),) = tracker.calls
    assert len(args) == 3 and kwargs == {}


def test_bad_frames_are_reported_with_their_path(tmp_path):
    with pytest.raises(ValueError, match="cannot read frame .*missing.png"):
        track_sequence([tmp_path / "missing.png"], _predict, _Recorder(True), (12, 16))
    paths = _images(tmp_path, [(0, 0, 0)], size=(20, 12))
    with pytest.raises(ValueError, match="image is 20x12, expected 16x12"):
        track_sequence(paths, _predict, _Recorder(True), (12, 16))


def test_crops_are_clipped_to_the_image():
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    inside, edge, outside = crops(image, [[2, 3, 6, 8], [-4, 10, 5, 40], [30, 30, 40, 40]])
    assert inside.shape == (5, 4, 3)
    assert edge.shape == (2, 5, 3)
    assert outside.size == 0


def test_template_tracker_gives_the_same_tracks_as_iou(tmp_path):
    release = make_release(tmp_path / "release")
    dets = tmp_path / "dets"
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
        write_detections(dets / f"{chunk.chunk_id}.txt", rows)
    for name, spec in (("iou", "iou"), ("mine", "trackan.track.template_tracker:factory")):
        track_main(["--release-root", str(release), "--detections", str(dets), "--tracker", spec,
                    "--out", str(tmp_path / name)])  # fmt: skip
    for path in (tmp_path / "iou").glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        assert text and (tmp_path / "mine" / path.name).read_text(encoding="utf-8") == text
