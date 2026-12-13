"""Tests for the MOTChallenge converter on the organizers' synthetic example."""
# pylint: disable=missing-function-docstring

import configparser
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trackan.data.mot import (
    ConvertError,
    convert,
    read_id_map,
    read_mot,
    seqinfo,
    split_dir,
    tracker_lines,
    write_tracker,
)
from trackan.data.release import load_release

DEMO = Path("data/demo_001/participants")

pytestmark = pytest.mark.skipif(
    not DEMO.is_dir(), reason="run scripts/build_synthetic.sh to build the synthetic example"
)


@pytest.fixture(name="chunks", scope="module")
def demo_chunks():
    return load_release(DEMO)


@pytest.fixture(name="gt_root")
def converted(tmp_path, chunks):
    return convert(chunks, tmp_path / "mot")


def _seq(gt_root, chunk):
    return split_dir(gt_root, chunk.split) / chunk.chunk_id


def _official(chunk):
    """Raw annotation records of one chunk, keyed by (image name, track_id)."""
    records = json.loads((DEMO / chunk.split / chunk.chunk_id / "annotations.json").read_text())
    return {(r["image"], r["track_id"]): r["bbox"] for r in records}


def test_round_trip_restores_boxes_and_ids(gt_root, chunks):
    for chunk in chunks:
        seq = _seq(gt_root, chunk)
        back, ids = read_mot(seq / "gt" / "gt.txt"), read_id_map(seq / "gt" / "id_map.json")
        want = _official(chunk)
        got = {
            (chunk.frames[f - 1].image.name, ids[b.track_id]): (b.x, b.y, b.w, b.h)
            for f, boxes in back.items()
            for b in boxes
        }
        assert got == {k: (b["x"], b["y"], b["width"], b["height"]) for k, b in want.items()}


def test_ids_are_one_to_n_per_chunk(gt_root, chunks):
    for chunk in chunks:
        ids = read_id_map(_seq(gt_root, chunk) / "gt" / "id_map.json")
        assert sorted(ids) == list(range(1, len(chunk.track_ids) + 1))
        assert sorted(ids.values()) == sorted(chunk.track_ids)


def test_every_frame_has_every_fish(gt_root, chunks):
    for chunk in chunks:
        seq = _seq(gt_root, chunk)
        ini = configparser.ConfigParser()
        ini.read(seq / "seqinfo.ini")
        assert int(ini["Sequence"]["seqLength"]) == chunk.frame_count
        assert int(ini["Sequence"]["frameRate"]) == 30
        back = read_mot(seq / "gt" / "gt.txt")
        assert sorted(back) == list(range(1, chunk.frame_count + 1))
        n = len(chunk.track_ids)
        assert all(
            sorted(b.track_id for b in boxes) == list(range(1, n + 1)) for boxes in back.values()
        )


def test_gt_columns(gt_root, chunks):
    for line in (_seq(gt_root, chunks[0]) / "gt" / "gt.txt").read_text().splitlines():
        cols = line.split(",")
        assert len(cols) == 9 and cols[6:] == ["1", "1", "1"]


def test_seqmaps_list_chunks(gt_root, chunks):
    for split in ("train", "validate"):
        lines = (gt_root / "seqmaps" / f"CDC-{split}.txt").read_text().splitlines()
        assert lines == ["name"] + sorted(c.chunk_id for c in chunks if c.split == split)


def test_tracker_lines_format():
    assert tracker_lines([(2, 1, 1.5, 2, 3, 4, 0.9), (1, 3, 0, 0, 1, 1, 1)]) == [
        "1,3,0,0,1,1,1,-1,-1,-1",
        "2,1,1.5,2,3,4,0.9,-1,-1,-1",
    ]


def test_refuses_to_overwrite_without_flag(gt_root, chunks):
    with pytest.raises(ConvertError, match="--overwrite"):
        convert(chunks, gt_root.parent.parent)
    convert(chunks[:1], gt_root.parent.parent, overwrite=True)
    assert len(list(gt_root.glob("seqmaps/*.txt"))) == 1


def _trackeval():
    """Import TrackEval with the numpy aliases it still uses (np.float, np.int, np.bool)."""
    for name, alias in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, alias)
    return pytest.importorskip("trackeval")


def _gt_as_tracker(gt_root, chunks, trackers):
    for chunk in chunks:
        back = read_mot(_seq(gt_root, chunk) / "gt" / "gt.txt")
        rows = [(f, b.track_id, b.x, b.y, b.w, b.h, 1.0) for f, bs in back.items() for b in bs]
        write_tracker(
            trackers / f"CDC-{chunk.split}" / "gt_copy" / "data" / f"{chunk.chunk_id}.txt", rows
        )


def _evaluate(trackeval, gt_root, trackers, split):
    """Run TrackEval HOTA, CLEAR and Identity for one split, return per-sequence results."""
    eval_config = trackeval.Evaluator.get_default_eval_config()
    quiet = ("PRINT_RESULTS", "PRINT_CONFIG", "OUTPUT_SUMMARY", "OUTPUT_DETAILED", "PLOT_CURVES")
    eval_config.update({k: False for k in quiet} | {"USE_PARALLEL": False, "TIME_PROGRESS": False})
    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(gt_root),
            "TRACKERS_FOLDER": str(trackers),
            "BENCHMARK": "CDC",
            "SPLIT_TO_EVAL": split,
            "TRACKERS_TO_EVAL": ["gt_copy"],
            "PRINT_CONFIG": False,
        }
    )
    metrics = [
        trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    res, _ = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
    return res["MotChallenge2DBox"]["gt_copy"]


def test_trackeval_scores_gt_against_itself(tmp_path, gt_root, chunks):
    trackeval = _trackeval()
    trackers = tmp_path / "trackers" / "mot_challenge"
    _gt_as_tracker(gt_root, chunks, trackers)
    for split in ("train", "validate"):
        seqs = _evaluate(trackeval, gt_root, trackers, split)
        for chunk in (c for c in chunks if c.split == split):
            r = seqs[chunk.chunk_id]["pedestrian"]
            assert np.mean(r["HOTA"]["HOTA"]) == pytest.approx(1.0)
            assert r["Identity"]["IDF1"] == pytest.approx(1.0)
            assert r["CLEAR"]["MOTA"] == pytest.approx(1.0)


def test_trackeval_penalizes_an_id_swap(tmp_path, gt_root, chunks):
    trackeval = _trackeval()
    trackers = tmp_path / "trackers" / "mot_challenge"
    _gt_as_tracker(gt_root, chunks, trackers)
    chunk = next(c for c in chunks if c.split == "train" and len(c.track_ids) > 1)
    path = trackers / "CDC-train" / "gt_copy" / "data" / f"{chunk.chunk_id}.txt"
    half = chunk.frame_count // 2
    rows = []
    for f, boxes in read_mot(path).items():
        for b in boxes:
            i = {1: 2, 2: 1}.get(b.track_id, b.track_id) if f > half else b.track_id
            rows.append((f, i, b.x, b.y, b.w, b.h, 1.0))
    write_tracker(path, rows)
    r = _evaluate(trackeval, gt_root, trackers, "train")[chunk.chunk_id]["pedestrian"]
    assert r["CLEAR"]["MOTA"] < 1.0
    assert r["Identity"]["IDF1"] < 1.0
    assert np.mean(r["HOTA"]["HOTA"]) < 1.0


def test_seqinfo_accepts_frames_of_different_sizes(chunks):
    chunk = chunks[0]
    odd = replace(chunk.frames[-1], width=chunk.frames[0].width + 324)
    mixed = replace(chunk, frames=[*chunk.frames[:-1], odd])
    ini = configparser.ConfigParser()
    ini.read_string(seqinfo(mixed))
    assert int(ini["Sequence"]["imWidth"]) == chunk.frames[0].width
    assert int(ini["Sequence"]["seqLength"]) == chunk.frame_count


def test_seqinfo_rejects_frames_of_different_image_types(chunks):
    chunk = chunks[0]
    other = replace(chunk.frames[-1], image=chunk.frames[-1].image.with_suffix(".bmp"))
    with pytest.raises(ConvertError, match="image type"):
        seqinfo(replace(chunk, frames=[*chunk.frames[:-1], other]))
