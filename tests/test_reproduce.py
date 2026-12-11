"""Reproducing the team's tracking numbers on a small made-up release."""
# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections
from trackan.data.release import load_release
from trackan.score import reproduce


@pytest.fixture(name="setup")
def made_up(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"), ("02", "01")), frames=30)
    rng = np.random.default_rng(5)
    for chunk in load_release(release, check=False):
        rows = [
            (
                f.number,
                b.x + rng.normal(0, 2),
                b.y + rng.normal(0, 2),
                b.w,
                b.h,
                rng.uniform(0.1, 1),
            )
            for f in chunk.frames
            for b in f.boxes
            if rng.random() > 0.15
        ]
        write_detections(tmp_path / "dets" / f"{chunk.chunk_id}.txt", rows)
    return tmp_path, release


def test_the_two_scorers_agree_at_every_threshold(setup):
    tmp_path, release = setup
    rows = reproduce.sweep(
        [str(release)], "validate", ["0101", "0201"], tmp_path / "dets", tmp_path / "out",
        thresholds=(0.3, 0.5, 0.65),
    )  # fmt: skip
    assert [r["threshold"] for r in rows] == [0.3, 0.5, 0.65]
    for r in rows:
        assert r["det_f1_ours"] == pytest.approx(r["det_f1_team"])
        assert r["idf1_ours"] == pytest.approx(r["idf1_team"])
        assert 0 < r["idf1_team"] <= 1
    assert rows[0]["det_f1_team"] != rows[-1]["det_f1_team"]  # the threshold matters


def test_published_numbers_are_compared(setup):
    tmp_path, release = setup
    args = ["--release-root", str(release), "--chunks", "0101", "--dets", str(tmp_path / "dets"),
            "--thresholds", "0.5", "--at", "0.5", "--out", str(tmp_path / "out")]  # fmt: skip
    reproduce.main(args + ["--published", "0.0", "0.0"])
    assert "NOT reproduced" in (tmp_path / "out" / "reproduce.md").read_text(encoding="utf-8")
    row = json.loads((tmp_path / "out" / "reproduce.json").read_text(encoding="utf-8"))[0]
    reproduce.main(args + ["--published", str(row["det_f1_team"]), str(row["idf1_team"])])
    text = (tmp_path / "out" / "reproduce.md").read_text(encoding="utf-8")
    assert "**reproduced**" in text


def test_gap_filling_interpolates_inside_tracks_only():
    rows = [
        (1, 7, 0.0, 0.0, 10.0, 10.0, 0.9),
        (4, 7, 6.0, 3.0, 10.0, 10.0, 0.9),
        (3, 8, 5.0, 5.0, 4.0, 4.0, 0.9),
    ]
    filled = reproduce.fill_gaps(rows)
    assert [(r[0], r[1]) for r in filled] == [(1, 7), (2, 7), (3, 7), (3, 8), (4, 7)]
    assert filled[1][2:6] == pytest.approx((2.0, 1.0, 10.0, 10.0))


def test_a_baseline_can_hold_only_some_chunks(setup):
    from trackan.score import baseline, crosscheck

    tmp_path, release = setup
    config = {
        "version": "test",
        "score_cut": 0.5,
        "detectors": ["det"],
        "trackers": {
            "team": {
                "spec": "trackan.track.team_bytetrack:factory",
                "args": ["--tracker-param", "threshold=0.5"],
            }
        },
        "splits": {"held": {"split": "validate", "role": "report", "chunks": ["0201"]}},
    }
    (tmp_path / "run" / "det").mkdir(parents=True)
    (tmp_path / "dets").rename(tmp_path / "run" / "det" / "dets")
    base = tmp_path / "base"
    baseline.freeze(config, "held", [str(release)], tmp_path / "run", base)
    manifest = json.loads((base / "held" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunks"] == ["0201"] and list(manifest["recordings"]) == ["0201"]
    assert [p.name for p in (base / "held" / "det" / "tracks" / "team").glob("*.txt")] == [
        "0201.txt"
    ]
    assert [p.name for p in (base / "held" / "oracle" / "tracks" / "team").glob("*.txt")] == [
        "0201.txt"
    ]
    result = crosscheck.run(base, "held", [str(release)], tmp_path / "run")
    assert all(not r["differing"] for r in result["identity"].values())
    assert result["detection"]["det"]["chunks"] == 1
