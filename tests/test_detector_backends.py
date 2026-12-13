"""Tests for the RF-DETR detector backend (no weights or GPU needed)."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from trackan.track import detector_backends as backends


class _StubModel:
    def __init__(self, detections):
        self.detections = detections
        self.seen = None

    def predict(self, image, threshold):
        self.seen = (image, threshold)
        return self.detections


def _install_stub(monkeypatch, model):
    calls = {}

    class _RFDETR:
        @staticmethod
        def from_checkpoint(path, **kwargs):
            calls["args"] = (path, kwargs)
            return model

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETR=_RFDETR))
    return calls


def test_rfdetr_is_registered():
    assert "rfdetr" in backends.BUILTIN


def test_boxes_are_clipped_and_scored():
    detections = SimpleNamespace(
        xyxy=np.array([[-5.0, 2.0, 30.0, 20.0], [50.0, 50.0, 60.0, 60.0]]),
        confidence=np.array([0.9, 0.4]),
    )
    boxes = backends.boxes_from_rfdetr(detections, height=40, width=32)
    # the second box lies entirely outside the 32x40 frame and is dropped
    assert boxes.tolist() == [[0.0, 2.0, 30.0, 20.0, 0.9]]


def test_empty_detections_give_empty_array():
    empty = SimpleNamespace(xyxy=np.empty((0, 4)), confidence=np.empty((0,)))
    assert backends.boxes_from_rfdetr(empty, 10, 10).shape == (0, 5)


def test_detect_converts_bgr_to_rgb_and_uses_conf_floor(monkeypatch):
    model = _StubModel(
        SimpleNamespace(xyxy=np.array([[1.0, 1.0, 5.0, 5.0]]), confidence=np.array([0.7]))
    )
    calls = _install_stub(monkeypatch, model)
    detector = backends.build_detector("rfdetr", checkpoint="best.pth", device="cpu")
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[..., 0] = 255  # blue in BGR
    boxes = detector.detect(image)
    assert calls["args"] == ("best.pth", {"device": "cpu"})
    assert boxes.tolist() == [[1.0, 1.0, 5.0, 5.0, 0.7]]
    seen, threshold = model.seen
    assert threshold == 0.05
    assert seen[0, 0].tolist() == [0, 0, 255]  # RGB: blue is the last channel


def test_missing_rfdetr_package_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "rfdetr", None)  # makes `import rfdetr` fail
    with pytest.raises(RuntimeError, match="rfdetr is not importable"):
        backends.build_detector("rfdetr", checkpoint="best.pth")


def test_unknown_detector_still_rejected():
    with pytest.raises(ValueError, match="rfdetr"):
        backends.build_detector("nope")


class _Marks:
    """Finds the non-zero pixels of whatever it is given, as one box."""

    def detect(self, image):
        ys, xs = np.nonzero(image[:, :, 0])
        if not len(xs):
            return np.empty((0, 5))
        score = 0.5 + len(xs) / 1000
        return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, score]], float)


def test_tiles_cover_the_image():
    assert backends.tile_starts(500, 704, 0.2) == [0]
    starts = backends.tile_starts(1920, 704, 0.2)
    assert starts[0] == 0 and starts[-1] == 1920 - 704
    assert all(b - a <= 563 for a, b in zip(starts, starts[1:], strict=False))


def test_tiled_boxes_are_shifted_back_and_cut_off_parts_removed():
    image = np.zeros((100, 180, 3), np.uint8)
    image[40:50, 90:110] = 255  # whole in the right tile, cut off in the left one
    boxes = backends.TiledDetector(_Marks(), tile=100, overlap=0.2).detect(image)
    assert boxes[:, :4].tolist() == [[90, 40, 110, 50]]


def test_yolo26_boxes(monkeypatch):
    seen = {}

    class Boxes:
        xyxy = np.array([[-5.0, 1.0, 20.0, 30.0]])
        conf = np.array([0.8])

        def cpu(self):
            return self

        def numpy(self):
            return self

    class Yolo:
        def __init__(self, path):
            seen["path"] = path

        def predict(self, image, **options):
            seen.update(options)
            return [SimpleNamespace(boxes=Boxes())]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Yolo))
    detector = backends.build_detector("yolo26", checkpoint="w.pt")
    out = detector.detect(np.zeros((50, 40, 3), np.uint8))
    assert out.tolist() == [[0.0, 1.0, 20.0, 30.0, 0.8]]
    assert (seen["path"], seen["imgsz"], seen["conf"]) == ("w.pt", 960, 0.05)
