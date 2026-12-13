"""Our team-style pipeline against the team's own code (needs an export of its ``cdc`` package).

git archive origin/main src/cdc | tar -x -C TEAM     # in a clone of CDC-Challenge-2026
CDC_TEAM_SRC=TEAM/src uv run pytest tests/test_compare_team.py
"""
# pylint: disable=missing-function-docstring

import os
from pathlib import Path

import numpy as np
import pytest
from _synth_release import HEIGHT, WIDTH, make_release

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.score import compare_team

TEAM_SRC = os.environ.get("CDC_TEAM_SRC")
needs_team = pytest.mark.skipif(not TEAM_SRC, reason="set CDC_TEAM_SRC to the team's src folder")


@pytest.fixture(name="setup")
def made_up(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"), ("02", "01")), frames=40)
    rng = np.random.default_rng(11)
    for chunk in load_release(release, check=False):
        rows = []
        for f in chunk.frames:
            for b in f.boxes:
                if rng.random() > 0.2:
                    x, y = b.x + rng.normal(0, 3), b.y + rng.normal(0, 2)
                    rows.append((f.number, x, y, b.w, b.h, rng.uniform(0.05, 1)))
            if rng.random() < 0.3:  # sticks out of the image
                rows.append((f.number, WIDTH - 10.0, HEIGHT - 6.0, 30.0, 20.0, 0.9))
            if rng.random() < 0.3:  # a weak stray box
                rows.append((f.number, rng.uniform(0, 100), rng.uniform(0, 80), 12.0, 9.0, 0.35))
        write_detections(tmp_path / "dets" / f"{chunk.chunk_id}.txt", rows)
    return tmp_path, release


@needs_team
def test_every_stage_is_identical_to_the_team_code(setup):
    tmp_path, release = setup
    results = compare_team.compare(
        TEAM_SRC, [str(release)], "validate", ["0101", "0201"], tmp_path / "dets", (0.3, 0.5, 0.65)
    )
    assert len(results) == 6
    for r in results:
        assert r["identical"], r


@needs_team
def test_a_changed_tracker_is_noticed(setup, monkeypatch):
    from trackan.track import team_bytetrack

    tmp_path, release = setup
    original = team_bytetrack.factory
    monkeypatch.setattr(
        team_bytetrack,
        "factory",
        lambda fps, threshold=0.65, **kw: original(fps, float(threshold) + 0.1),
    )
    results = compare_team.compare(
        TEAM_SRC, [str(release)], "validate", ["0101", "0201"], tmp_path / "dets", (0.3, 0.5)
    )
    assert not results[0]["identical"] and not results[3]["identical"]


def test_the_table_names_each_stage():
    text = compare_team.format_results(
        [
            {"stage": "1 a", "identical": True, "difference": 0.0, "note": ""},
            {"stage": "2 b", "identical": False, "difference": 0.5, "note": "x"},
        ]
    )
    assert "| 1 a | identical |" in text and "| 2 b | DIFFERENT | 0.5 | x |" in text


def test_a_folder_without_the_team_package_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no cdc package"):
        compare_team.import_team(Path(tmp_path))


@needs_team
def test_the_model_stages_agree_for_the_same_model_and_catch_a_different_one(setup):
    from trackan.track.detector_backends import RfdetrTeamDetector

    tmp_path, release = setup
    team = compare_team.import_team(TEAM_SRC)

    def ours(seed):
        detector = object.__new__(RfdetrTeamDetector)
        detector.model, detector.min_score, detector.batch = compare_team._StandIn(seed), 0.1, 8
        return detector

    ids = ["0101"]
    same = compare_team.stage_models(
        team, [str(release)], "validate", ids, compare_team._StandIn(3), ours(3), tmp_path / "a"
    )
    assert all(r["identical"] for r in same), same
    other = compare_team.stage_models(
        team, [str(release)], "validate", ids, compare_team._StandIn(3), ours(4), tmp_path / "b"
    )
    assert not other[0]["identical"]
