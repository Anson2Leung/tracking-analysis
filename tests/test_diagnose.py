"""The detection diagnosis on small made-up chunks."""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.score import diagnose


def test_matching_is_one_to_one_and_exact_at_the_threshold():
    ious = np.array([[0.9, 0.6], [0.7, 0.0]])
    truth, boxes = diagnose.matched_truth(ious, 0.5)
    assert truth.tolist() == [True, True] and boxes.tolist() == [True, True]
    truth, _ = diagnose.matched_truth(np.array([[0.9], [0.8]]), 0.5)
    assert truth.sum() == 1  # one box cannot serve two fish
    truth, _ = diagnose.matched_truth(np.array([[0.4999]]), 0.5)
    assert not truth.any()


@pytest.fixture(name="setup")
def made_up(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"),), frames=20)
    (chunk,) = load_release(release, check=False)
    rows = []
    for f in chunk.frames:
        for i, b in enumerate(f.boxes):
            if i == 0:
                continue  # the first fish is never detected
            conf = 0.2 if i == 1 else 0.9  # the second fish only with low confidence
            rows.append((f.number, b.x, b.y, b.w, b.h, conf))
        rows.append((f.number, 0.0, 0.0, 6.0, 6.0, 0.8))  # a box on no fish
    write_detections(tmp_path / "run" / "det" / "dets" / f"{chunk.chunk_id}.txt", rows)
    return tmp_path, release, chunk


def test_recall_by_floor_and_unmatched_boxes(setup):
    tmp_path, release, chunk = setup
    results, _ = diagnose.analyse([str(release)], "validate", tmp_path / "run", ["det"], None, 0)
    d = results["det"]
    fish, frames = len(chunk.frames[0].boxes), len(chunk.frames)
    assert fish == 2
    assert d.recall.cells[(0.05, "all")] == [frames, frames * fish]  # only the second fish
    assert d.recall.cells[(0.5, "all")] == [0, frames * fish]  # its confidence is 0.2
    assert d.by_iou.cells[(0.75, "all")] == d.by_iou.cells[(0.5, "all")]
    assert d.unmatched.cells[((0.5, 1.01), "all")] == [frames, frames]  # the 0.8 box on no fish
    assert d.unmatched.cells[((0.1, 0.3), "all")] == [0, frames]  # the 0.2 box is on a fish
    assert not d.has_flags
    assert "No `interpolated` flag" in diagnose.format_report(results, "made up")


def test_interpolated_labels_are_told_apart(setup):
    tmp_path, release, chunk = setup
    path = release / "validate" / chunk.chunk_id / "annotations.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    for r in records:
        r["interpolated"] = not r["image"].endswith(("1001.jpg", "1011.jpg"))  # frames 1 and 11
    path.write_text(json.dumps(records), encoding="utf-8")
    results, _ = diagnose.analyse([str(release)], "validate", tmp_path / "run", ["det"], None, 0)
    d = results["det"]
    assert d.has_flags
    assert d.label.cells[(0.05, "hand", "all")][1] > 0
    assert d.label.cells[(0.05, "interpolated", "all")][1] > d.label.cells[(0.05, "hand", "all")][1]
    assert d.distance.cells[(0.05, "labeled")][1] == d.label.cells[(0.05, "hand", "all")][1]
    assert "labeled" in diagnose.format_report(results, "made up")


def test_gallery_and_report_files(setup):
    tmp_path, release, _ = setup
    diagnose.main(
        ["--release-root", str(release), "--split", "validate", "--dets-run", str(tmp_path / "run"),
         "--detectors", "det", "--gallery", "3", "--out", str(tmp_path / "out")]
    )  # fmt: skip
    assert (tmp_path / "out" / "diagnose.md").is_file()
    assert len(list((tmp_path / "out" / "gallery" / "det" / "false_boxes").glob("*.png"))) == 3
    assert len(list((tmp_path / "out" / "gallery" / "det" / "missed_fish").glob("*.png"))) == 3
