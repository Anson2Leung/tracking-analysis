"""Tests for the detect-only command and its hand-off to tracking and scoring."""
# pylint: disable=missing-function-docstring

import sys
import types

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import read_rows
from trackan.score.track import score
from trackan.track.detector_backends import (
    boxes_from_yolox,
    build_detector,
    clip_boxes,
    parse_value,
)
from trackan.track.run_tracker import main as track_main
from trackan.track.sequences import release_chunks
from trackan.track.write_detections import main as detect_main

FRAMES = 12


class FakeDetector:
    """Returns the two synthetic fish for each frame, counting calls in file order."""

    def __init__(self, **params):
        self.params = params
        self.calls = 0

    def detect(self, image):
        assert image.ndim == 3 and image.shape[2] == 3
        n = self.calls % FRAMES + 1  # frames within a chunk are visited in order
        self.calls += 1
        return np.array(
            [[10 + 3 * n, 20, 34 + 3 * n, 36, 0.9], [30 + 3 * n, 80, 54 + 3 * n, 96, 0.8]]
        )


@pytest.fixture(name="release")
def synthetic_release(tmp_path):
    return make_release(tmp_path / "release", frames=FRAMES)


@pytest.fixture(autouse=True)
def fake_detector_module(monkeypatch):
    module = types.ModuleType("fake_detector_module")
    module.make = lambda **params: FakeDetector(**params)
    monkeypatch.setitem(sys.modules, "fake_detector_module", module)


def _detect(release, out, *extra):
    detect_main(
        ["--release-root", str(release), "--detector", "fake_detector_module:make",
         "--out", str(out), *extra]
    )  # fmt: skip


def test_release_chunks_come_from_the_manifest(release):
    sequences = release_chunks([release], "validate")
    assert [name for name, _ in sequences] == ["0101", "0201"]
    assert len(sequences[0][1]) == FRAMES
    assert all(path.is_file() for path in sequences[0][1])


def test_writes_one_det_file_per_chunk(tmp_path, release):
    out = tmp_path / "dets"
    _detect(release, out)
    rows = read_rows(out / "0101.txt")
    assert sorted(rows) == list(range(1, FRAMES + 1))
    track_id, x, y, w, h, conf = rows[1][0]
    assert (track_id, x, y, w, h, conf) == (-1, 13.0, 20.0, 24.0, 16.0, 0.9)
    assert len(rows[1]) == 2


def test_detect_then_track_then_score(tmp_path, release):
    dets, tracks = tmp_path / "dets", tmp_path / "tracks"
    _detect(release, dets)
    track_main(
        ["--release-root", str(release), "--detections", str(dets), "--tracker", "iou",
         "--out", str(tracks)]
    )  # fmt: skip
    scores = score(tracks, "validate", release_roots=[release])["COMBINED"]
    assert scores["IDF1"] > 0.99
    assert scores["HOTA"] > 0.99


def test_existing_files_need_a_flag(tmp_path, release):
    out = tmp_path / "dets"
    _detect(release, out)
    with pytest.raises(SystemExit, match="already exists"):
        _detect(release, out)
    _detect(release, out, "--overwrite")


def test_skip_existing_resumes_without_redetecting(tmp_path, release, monkeypatch):
    out = tmp_path / "dets"
    _detect(release, out)
    (out / "0201.txt").unlink()  # pretend the run stopped before the last chunk
    kept = (out / "0101.txt").read_text()
    detectors = []
    module = sys.modules["fake_detector_module"]
    module.make = lambda **params: detectors.append(FakeDetector(**params)) or detectors[-1]
    _detect(release, out, "--skip-existing")
    assert detectors[0].calls == FRAMES  # only the missing chunk was run
    assert (out / "0101.txt").read_text() == kept
    assert (out / "0201.txt").exists()


def test_image_sequence_mode(tmp_path, release):
    out = tmp_path / "dets"
    folder = release / "validate" / "0101" / "images"
    detect_main(
        ["--sequence", f"0101={folder}", "--detector", "fake_detector_module:make",
         "--out", str(out)]
    )  # fmt: skip
    assert sorted(read_rows(out / "0101.txt")) == list(range(1, FRAMES + 1))


def test_params_reach_a_custom_detector(tmp_path, release):
    seen = []
    module = sys.modules["fake_detector_module"]
    module.make = lambda **params: seen.append(params) or FakeDetector(**params)
    _detect(release, tmp_path / "dets", "--param", "weights=a.pt", "--param", "scale=2",
            "--param", "half=true", "--conf", "0.2")  # fmt: skip
    assert seen == [{"weights": "a.pt", "scale": 2, "half": True, "conf": 0.2}]


def test_argument_errors(tmp_path, release):
    with pytest.raises(SystemExit):  # yolox needs its experiment and checkpoint
        detect_main(["--release-root", str(release), "--out", str(tmp_path / "d")])
    with pytest.raises(SystemExit):  # bad --param
        _detect(release, tmp_path / "d", "--param", "novalue")
    with pytest.raises(ValueError, match="unknown detector"):
        build_detector("nonsense")
    with pytest.raises(ValueError, match="cannot load detector"):
        build_detector("fake_detector_module:missing")


def test_parse_value():
    assert (parse_value("3"), parse_value("0.5"), parse_value("True"), parse_value("x")) == (
        3,
        0.5,
        True,
        "x",
    )


def test_yolox_rows_are_rescaled_to_original_pixels():
    # x1, y1, x2, y2, objectness, class confidence, class; input was resized by 0.5
    rows = np.array([[5.0, 10.0, 17.0, 18.0, 0.5, 0.8, 0.0]])
    (box,) = boxes_from_yolox(rows, 0.5)
    assert box == pytest.approx([10.0, 20.0, 34.0, 36.0, 0.4])
    assert boxes_from_yolox(None, 0.5).shape == (0, 5)
    assert boxes_from_yolox(np.empty((0, 7)), 0.5).shape == (0, 5)


def test_clip_boxes_to_the_image():
    boxes = np.array([[-5.0, 10.0, 50.0, 200.0, 0.9], [200.0, 10.0, 210.0, 20.0, 0.9]])
    clipped = clip_boxes(boxes, 100, 160)
    assert clipped.tolist() == [[0.0, 10.0, 50.0, 100.0, 0.9]]  # second box is outside


def test_load_checkpoint_handles_numpy_scalars_in_yolox_checkpoints(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from trackan.track.detector_backends import load_checkpoint

    path = tmp_path / "ckpt.pth"
    # YOLOX stores a NumPy scalar (best_ap), which torch.load(weights_only=True) rejects.
    torch.save({"model": {"w": torch.zeros(2)}, "best_ap": np.float64(0.31)}, path)
    state = load_checkpoint(str(path))
    assert state["model"]["w"].shape == (2,)
    assert float(state["best_ap"]) == pytest.approx(0.31)
    plain = tmp_path / "plain.pth"
    torch.save({"model": {"w": torch.ones(1)}}, plain)
    capsys.readouterr()
    load_checkpoint(str(plain))
    assert "full unpickling" not in capsys.readouterr().err  # no fallback needed


def test_timing_file_is_written_and_resumed_runs_add_to_it(tmp_path, release):
    import json

    out = tmp_path / "dets"
    _detect(release, out)
    timing = json.loads((out / "_timing.json").read_text())
    assert timing["frames"] == 2 * FRAMES and timing["detector"] == "fake_detector_module:make"
    assert timing["fps"] is None or timing["fps"] > 0
    assert not (out / "_timing.json").name.endswith(".txt")  # never mistaken for a sequence
    _detect(release, out, "--skip-existing")  # nothing new detected: the file is left alone
    assert json.loads((out / "_timing.json").read_text())["frames"] == 2 * FRAMES
