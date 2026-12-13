"""Tests for the boxmot tracker adapter, using a stub in place of the real library."""
# pylint: disable=missing-function-docstring

import sys
import types

import numpy as np
import pytest

from trackan.track import adapters
from trackan.track.trackers import tracker_factory


class _StubTracker:
    """Records its inputs and returns one track per detection (boxmot's row layout)."""

    def __init__(self, name, options):
        self.name, self.options = name, options
        self.seen = []
        self.frames = []

    def update(self, dets, frame):
        self.seen.append((dets.copy(), frame.shape))
        self.frames.append(frame)
        # x1, y1, x2, y2, id, conf, cls, detection index; ids start at 0 like boxmot
        return np.array(
            [[d[0], d[1], d[2], d[3], i, d[4], 0, i] for i, d in enumerate(dets)], dtype=float
        ).reshape((-1, 8))


@pytest.fixture(name="stub")
def stub_boxmot(monkeypatch):
    created = []

    def create_tracker(name, **options):
        if "bogus" in options:
            raise TypeError("unexpected keyword argument 'bogus'")
        created.append(_StubTracker(name, options))
        return created[-1]

    monkeypatch.setitem(sys.modules, "boxmot", types.SimpleNamespace(create_tracker=create_tracker))
    return created


def test_boxmot_spec_does_not_go_through_module_factory_lookup(stub):
    make = tracker_factory("boxmot:ocsort", options={"max_age": 7})
    tracker = make()
    assert stub[0].name == "ocsort" and stub[0].options == {"max_age": 7}
    assert tracker.name == "ocsort"


def test_update_converts_boxes_scores_and_ids(stub):
    tracker = tracker_factory("boxmot:bytetrack")()
    targets = tracker.update(np.array([[10.0, 20.0, 50.0, 60.0, 0.9]]), [48, 64], [48, 64])
    dets, shape = stub[0].seen[0]
    assert dets.tolist() == [[10.0, 20.0, 50.0, 60.0, 0.9, 0.0]]  # a class column is added
    assert shape == (48, 64, 3)  # a blank frame of the real size
    (target,) = targets
    assert target.track_id == 1  # boxmot's 0 becomes 1
    assert tuple(target.tlwh) == (10.0, 20.0, 40.0, 40.0)
    assert target.score == pytest.approx(0.9)


def test_boxes_are_rescaled_to_original_pixels(stub):
    tracker = tracker_factory("boxmot:ocsort")()
    tracker.update(np.array([[10.0, 10.0, 20.0, 20.0, 0.5]]), [100, 200], [50, 100])  # scale 0.5
    assert stub[0].seen[0][0][0, :4].tolist() == [20.0, 20.0, 40.0, 40.0]


def test_no_detections_gives_no_targets(stub):
    tracker = tracker_factory("boxmot:ocsort")()
    assert tracker.update(np.empty((0, 5)), [48, 64], [48, 64]) == []


def test_botsort_defaults_to_motion_only(stub):
    tracker_factory("boxmot:botsort")()
    assert stub[0].options == {"use_cmc": False, "use_embeddings": False}
    tracker_factory("boxmot:botsort", options={"use_cmc": True})()
    assert stub[1].options["use_cmc"] is True  # explicit options win


def test_frames_are_asked_for_only_when_an_option_needs_pixels(stub):
    assert not tracker_factory("boxmot:botsort")().needs_frames
    assert not tracker_factory("boxmot:ocsort")().needs_frames
    tracker = tracker_factory("boxmot:botsort", options={"use_cmc": True})()
    assert tracker.needs_frames
    frame = np.full((48, 64, 3), 7, dtype=np.uint8)
    tracker.update(np.empty((0, 5)), [48, 64], [48, 64], image=frame)
    assert stub[-1].seen[0][1] == (48, 64, 3)
    assert stub[-1].frames[0] is frame  # the real image, not a blank one


@pytest.fixture(name="reid")
def stub_reid(monkeypatch):
    loaded = []

    def create_reid_encoder(config):
        if config["model"] == "missing":
            raise OSError("no such weights")
        loaded.append(config)
        return f"encoder {len(loaded)}"

    module = types.SimpleNamespace(
        ReIDConfig=lambda model, device: {"model": model, "device": device},
        create_reid_encoder=create_reid_encoder,
    )
    monkeypatch.setitem(sys.modules, "boxmot.reid", module)
    adapters._reid_encoder.cache_clear()
    yield loaded
    adapters._reid_encoder.cache_clear()


def test_reid_model_is_loaded_once_and_shared(stub, reid):
    options = {"use_embeddings": True, "reid_device": "cuda:0"}
    make = tracker_factory("boxmot:botsort", options=options)
    assert make().needs_frames and make().needs_frames
    assert reid == [{"model": "osnet-x0-25-msmt17", "device": "cuda:0"}]
    assert stub[0].options["reid"] == stub[1].options["reid"] == "encoder 1"
    assert "reid_device" not in stub[0].options
    tracker_factory("boxmot:botsort", options={"use_embeddings": True, "reid_model": "fish.pt"})()
    assert reid[-1]["model"] == "fish.pt"


def test_reid_settings_without_embeddings_or_with_bad_weights_fail(stub, reid):
    with pytest.raises(ValueError, match="need use_embeddings"):
        tracker_factory("boxmot:botsort", options={"reid_model": "fish.pt"})()
    with pytest.raises(RuntimeError, match="cannot load re-ID model 'missing'"):
        tracker_factory(
            "boxmot:botsort", options={"use_embeddings": True, "reid_model": "missing"}
        )()


def test_unknown_option_is_a_clear_value_error(stub):
    with pytest.raises(ValueError, match="cannot build tracker 'ocsort'"):
        tracker_factory("boxmot:ocsort", options={"bogus": 1})()


def test_missing_boxmot_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "boxmot", None)
    with pytest.raises(RuntimeError, match="uv sync --extra trackers"):
        tracker_factory("boxmot:ocsort")()


def test_empty_name_rejected():
    with pytest.raises(ValueError, match="needs a name"):
        tracker_factory("boxmot:")
