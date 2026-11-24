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
