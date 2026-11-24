"""Tests for sequence-level ByteTrack inference and MOT output."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trackan.data.mot import read_mot, read_rows
from trackan.track.sequences import image_paths
from trackan.track.trackers import track_sequence
from trackan.track.yolox_bytetrack import run_sequences


def _image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"image placeholder")
    return path


def test_image_paths_sort_supported_images_and_ignore_other_files(tmp_path):
    folder = tmp_path / "images"
    _image(folder / "000002.jpg")
    _image(folder / "000001.PNG")
    (folder / "notes.csv").write_text("ignore")

    assert [p.name for p in image_paths(folder)] == ["000001.PNG", "000002.jpg"]


def test_track_sequence_advances_tracker_when_frame_has_no_detections(tmp_path):
    paths = [_image(tmp_path / "1.jpg"), _image(tmp_path / "2.jpg")]

    class Tracker:
        def __init__(self):
            self.frames = []

        def update(self, detections, dimensions, image_size):
            self.frames.append((detections.shape, dimensions, image_size))
            return [SimpleNamespace(track_id=7, tlwh=(1, 2, 3, 4), score=0.9)]

    tracker = Tracker()
    results = iter(
        [
            (None, {"height": 20, "width": 30}),
            (np.empty((0, 5)), {"height": 20, "width": 30}),
        ]
    )
    rows = track_sequence(paths, lambda _: next(results), tracker, (640, 640))

    assert tracker.frames[0] == ((0, 5), [20, 30], (640, 640))
    assert tracker.frames[1][1:] == ([20, 30], (640, 640))
    assert [row[:2] for row in rows] == [(1, 7), (2, 7)]


def test_run_sequences_resets_tracker_and_writes_mot_files(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _image(first / "000001.jpg")
    _image(second / "000001.jpg")
    created = []

    class Tracker:
        def __init__(self):
            self.updated = False

        def update(self, detections, dimensions, image_size):
            assert not self.updated
            self.updated = True
            return [SimpleNamespace(track_id=len(created), tlwh=(2, 3, 4, 5), score=0.75)]

    def factory():
        tracker = Tracker()
        created.append(tracker)
        return tracker

    outputs = run_sequences(
        [("seq_a", first), ("seq_b", second)],
        tmp_path / "tracker",
        lambda _: (object(), {"height": 100, "width": 200}),
        factory,
        (640, 640),
    )

    assert len(created) == 2
    assert [p.name for p in outputs] == ["seq_a.txt", "seq_b.txt"]
    assert read_mot(outputs[0])[1][0].track_id == 1
    assert read_mot(outputs[1])[1][0].track_id == 2
    assert outputs[0].read_text() == "1,1,2,3,4,5,0.75,-1,-1,-1\n"


def test_missing_or_empty_sequence_fails(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        image_paths(tmp_path / "missing")
    with pytest.raises(ValueError, match="no supported images"):
        image_paths(tmp_path)


def test_duplicate_sequence_names_fail(tmp_path):
    folder = tmp_path / "images"
    _image(folder / "000001.jpg")
    sequence = [("same", folder), ("same", folder)]
    with pytest.raises(ValueError, match="duplicate sequence"):
        run_sequences(
            sequence,
            tmp_path / "out",
            lambda _: (None, {"height": 10, "width": 10}),
            lambda: object(),
            (640, 640),
        )


def test_existing_output_requires_overwrite(tmp_path):
    folder = tmp_path / "images"
    _image(folder / "000001.jpg")
    output = tmp_path / "out" / "seq.txt"
    output.parent.mkdir()
    output.write_text("keep me")
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_sequences(
            [("seq", folder)],
            output.parent,
            lambda _: (None, {"height": 10, "width": 10}),
            lambda: object(),
            (640, 640),
        )
    assert output.read_text() == "keep me"


def test_run_sequences_can_save_detections_in_original_pixels(tmp_path):
    folder = tmp_path / "images"
    _image(folder / "000001.jpg")
    _image(folder / "000002.jpg")

    class Tracker:
        def update(self, detections, dimensions, image_size):
            return []

    # YOLOX output: x1, y1, x2, y2, objectness, class confidence, class id, in a 320-wide input
    # for a 640x480 image: scale = min(240/480, 320/640) = 0.5
    frames = iter(
        [
            (np.array([[10.0, 20.0, 30.0, 40.0, 0.5, 0.8, 0.0]]), {"height": 480, "width": 640}),
            (None, {"height": 480, "width": 640}),
        ]
    )
    run_sequences(
        [("seq", folder)],
        tmp_path / "tracks",
        lambda _: next(frames),
        Tracker,
        (240, 320),
        detections_dir=tmp_path / "dets",
    )
    rows = read_rows(tmp_path / "dets" / "seq.txt")
    assert list(rows) == [1]  # frame 2 had no detections
    track_id, x, y, w, h, conf = rows[1][0]
    assert track_id == -1
    assert (x, y, w, h) == (20.0, 40.0, 40.0, 40.0)
    assert conf == pytest.approx(0.4)
