"""Error analysis on small made-up sequences."""
# pylint: disable=missing-function-docstring

import json
from types import SimpleNamespace

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import write_detections
from trackan.data.release import Box, load_release
from trackan.score import baseline, errors
from trackan.score.track import score
from trackan.track import run_tracker

A, B = (10, 10, 20, 20), (100, 60, 20, 20)


def _chunk(*frames):
    """Frames given as ``{fish id: box}``."""
    return SimpleNamespace(
        frames=[
            SimpleNamespace(number=n, height=200, boxes=[Box(i, *box) for i, box in f.items()])
            for n, f in enumerate(frames, start=1)
        ]
    )


def _rows(*frames):
    """MOT rows per frame number from ``{id: box}`` or ``{id: (box, confidence)}``."""
    out = {}
    for n, frame in enumerate(frames, start=1):
        out[n] = [
            (i, *value[0], value[1]) if len(value) == 2 else (i, *value, 0.9)
            for i, value in frame.items()
        ]
    return out


def _run(chunk, tracks, detections=None):
    counts = errors.Counts()
    errors.analyse_chunk(chunk, tracks, detections, counts)
    return counts.as_dict()["all"]


def test_lost_matches_by_detection_state():
    chunk = _chunk(*[{1: A}] * 4)
    tracks = _rows({7: A}, {}, {}, {})
    detections = _rows({0: A}, {0: A}, {0: (A, 0.2)}, {0: (A, 0.05)})
    result = _run(chunk, tracks, detections)
    assert result["lost"] == {"no track box": 1, "weak detection": 1, "nothing there": 1}
    assert result["fish"] == {"boxes": 4, "identity matched": 1}
    assert "switch" not in result


def test_badly_placed_box_is_told_apart_from_nothing():
    shifted = (22, 10, 20, 20)  # IoU 0.25 with A
    chunk = _chunk({1: A}, {1: A, 2: shifted})
    # frame 1: only a misplaced box; frame 2: the one box nearby belongs to fish 2
    result = _run(chunk, {}, _rows({0: shifted}, {0: shifted}))
    assert result["lost"] == {"box nearby": 1, "nothing there": 1, "no track box": 1}


def test_switch_after_missed_frames():
    chunk = _chunk(*[{1: A}] * 5)
    tracks = _rows({7: A}, {7: A}, {}, {8: A}, {8: A})
    detections = _rows({0: A}, {0: A}, {}, {0: A}, {0: A})
    result = _run(chunk, tracks, detections)
    assert result["switch"] == {"total": 1, "detection gap": 1}
    assert result["lost"] == {"wrong identity": 2, "nothing there": 1}
    assert result["false"] == {"on a fish, wrong identity": 2}


def test_crossing_fish_swap_identities():
    near = (14, 10, 20, 20)  # IoU 2/3 with A
    chunk = _chunk({1: A, 2: B}, {1: A, 2: near}, {1: A, 2: B})
    tracks = _rows({7: A, 8: B}, {}, {8: A, 7: B})
    result = _run(chunk, tracks)
    assert result["switch"]["total"] == 2
    assert result["switch"]["overlap 0.3"] == 2
    assert "none" not in result["switch"]


def test_old_identity_moves_to_a_false_box_and_annotation_gap():
    chunk = _chunk({1: A}, {}, {1: A})
    tracks = _rows({7: A}, {}, {7: B, 8: A})
    result = _run(chunk, tracks)
    assert result["switch"] == {"total": 1, "annotation gap": 1, "old ID on a false box": 1}
    assert result["false"]["matching no fish"] == 1


def test_sizes():
    assert errors.sizes_of(np.array([0, 0, 20, 20]), 1000) == ("under 32x32", "under 5%")
    assert errors.sizes_of(np.array([0, 0, 200, 200]), 1000) == ("over 96x96", "15% or more")


@pytest.fixture(name="frozen")
def frozen_baseline(tmp_path):
    """A baseline on boxes with dropouts, so that there are errors to count."""
    release = make_release(tmp_path / "release", frames=40)
    rng = np.random.default_rng(1)
    for chunk in load_release(release, check=False):
        rows = [
            (f.number, b.x + rng.normal(0, 3), b.y + rng.normal(0, 2), b.w, b.h, rng.random())
            for f in chunk.frames
            for b in f.boxes
        ]
        write_detections(tmp_path / "run" / "det" / "dets" / f"{chunk.chunk_id}.txt", rows)
    config = {
        "version": "test",
        "score_cut": 0.3,
        "detectors": ["det"],
        "trackers": {"iou": {"spec": "iou", "args": ["--min-score", "0.3", "--max-age", "2"]}},
        "splits": {"synth": {"split": "validate", "role": "holdout"}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    baseline.freeze(config, "synth", [str(release)], tmp_path / "run", tmp_path / "base", False)
    return tmp_path, release, config


def test_counts_agree_with_the_official_score_on_the_tune_half(frozen):
    tmp_path, release, config = frozen
    errors.main(
        ["--config", str(tmp_path / "config.json"), "--base", str(tmp_path / "base"),
         "--name", "synth", "--release-root", str(release), "--dets-run", str(tmp_path / "run"),
         "--tracker", "iou", "--out", str(tmp_path / "out")]
    )  # fmt: skip
    results = json.loads((tmp_path / "out" / "errors.json").read_text(encoding="utf-8"))
    assert list(results) == ["det", "oracle"]
    for result in results.values():
        assert result["chunks"] == 1  # the other recording is holdout
        assert result["all"].get("switch", {}).get("total", 0) == result["official"]["IDSW"]
        assert sum(result["all"].get("lost", {}).values()) == result["official"]["IDFN"]
        assert sum(result["all"].get("false", {}).values()) == result["official"]["IDFP"]
    assert results["det"]["official"]["IDSW"] > 0
    assert "## Lost identity matches" in (tmp_path / "out" / "errors.md").read_text("utf-8")


def test_switch_count_matches_trackeval_on_crowded_boxes(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"),), frames=40)
    rng = np.random.default_rng(3)
    (chunk,) = load_release(release, check=False)
    rows = {
        f.number: [
            (int(rng.integers(1, 4)) * 10 + b.track_id, b.x + rng.normal(0, 4), b.y, b.w, b.h, 1.0)
            for b in f.boxes
            if rng.random() > 0.2
        ]
        for f in chunk.frames
    }
    tracks = tmp_path / "tracks"
    run_tracker.write_tracker(
        tracks / f"{chunk.chunk_id}.txt", [(n, *row) for n, items in rows.items() for row in items]
    )
    official = score(tracks, "validate", release_roots=[release], bounds_tolerance=None)
    result = _run(chunk, rows)
    assert result["switch"]["total"] == official["COMBINED"]["IDSW"] > 0
    assert sum(result["lost"].values()) == official["COMBINED"]["IDFN"]


def test_a_report_split_is_refused(frozen):
    tmp_path, release, config = frozen
    config["splits"]["synth"]["role"] = "report"
    with pytest.raises(ValueError, match="tuning half"):
        errors.analyse(tmp_path / "base", "synth", [str(release)], tmp_path / "run", config, "iou")
