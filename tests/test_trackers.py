"""Tests for the swappable tracker registry and the built-in IoU tracker."""
# pylint: disable=missing-function-docstring

import sys
import types

import numpy as np
import pytest

from trackan.track.trackers import IouTracker, tracker_factory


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
