"""The scorer cross-check on a small made-up baseline."""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.score import baseline, crosscheck


@pytest.fixture(name="frozen")
def frozen_baseline(tmp_path):
    release = make_release(tmp_path / "release", frames=30)
    rng = np.random.default_rng(2)
    for chunk in load_release(release, check=False):
        rows = [
            (f.number, b.x + rng.normal(0, 3), b.y + rng.normal(0, 2), b.w, b.h, rng.random())
            for f in chunk.frames
            for b in f.boxes
            if rng.random() > 0.1
        ]
        rows += [
            (f.number, 140.0, 100.0, 30.0, 30.0, 0.9) for f in chunk.frames[::5]
        ]  # past the edge
        write_detections(tmp_path / "run" / "det" / "dets" / f"{chunk.chunk_id}.txt", rows)
    config = {
        "version": "test",
        "score_cut": 0.3,
        "detectors": ["det"],
        "trackers": {"iou": {"spec": "iou", "args": ["--min-score", "0.3", "--max-age", "2"]}},
        "splits": {"synth": {"split": "validate", "role": "holdout"}},
    }
    baseline.freeze(config, "synth", [str(release)], tmp_path / "run", tmp_path / "base")
    return tmp_path, release


def test_both_scorers_agree_on_every_chunk(frozen, capsys):
    tmp_path, release = frozen
    crosscheck.main(
        ["--base", str(tmp_path / "base"), "--name", "synth", "--release-root", str(release),
         "--dets-run", str(tmp_path / "run"), "--out", str(tmp_path / "out")]
    )  # fmt: skip
    assert "agree for every chunk" in capsys.readouterr().out
    result = json.loads((tmp_path / "out" / "crosscheck.json").read_text(encoding="utf-8"))
    assert list(result["identity"]) == ["det / iou", "oracle / iou"]
    for row in result["identity"].values():
        assert row["differing"] == [] and row["ours"] == row["reference"]
        assert row["idf1_ours"] == pytest.approx(row["idf1_reference"])
    det = result["detection"]["det"]
    assert det["differing"] == [] and det["sd_ours"] == pytest.approx(det["sd_reference"])
    assert det["sd_frozen"] == pytest.approx(det["sd_ours"])  # same settings as the freeze
    assert (tmp_path / "out" / "crosscheck.md").is_file()


def test_a_scorer_difference_is_reported(frozen, monkeypatch):
    tmp_path, release = frozen
    monkeypatch.setattr(crosscheck, "reference_identity", lambda chunk, tracks: (0, 0, 0))
    result = crosscheck.run(tmp_path / "base", "synth", [str(release)], tmp_path / "run")
    assert result["identity"]["det / iou"]["differing"]
    assert "Differences: tracking det / iou" in crosscheck.format_report(result)


def test_other_detections_than_the_baseline_are_refused(frozen):
    tmp_path, release = frozen
    path = tmp_path / "run" / "det" / "dets" / "0101.txt"
    path.write_text(
        path.read_text(encoding="utf-8") + "1,-1,1,1,5,5,0.9,-1,-1,-1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not the baseline's detections"):
        crosscheck.run(tmp_path / "base", "synth", [str(release)], tmp_path / "run")
