"""Frozen baseline and the comparison against it."""
# pylint: disable=missing-function-docstring

import json
import shutil

import pytest
from _synth_release import make_release

from trackan.data.mot import read_rows, write_detections
from trackan.data.release import load_release
from trackan.score import baseline, compare


def _config(path):
    config = {
        "version": "test",
        "score_cut": 0.3,
        "detectors": ["det"],
        "trackers": {"iou": {"spec": "iou", "args": ["--min-score", "0.3"]}},
        "splits": {"synth": {"split": "validate", "role": "tune"}},
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture(name="frozen")
def frozen_baseline(tmp_path):
    release = make_release(tmp_path / "release")
    run = tmp_path / "run"
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
        rows += [(f.number, 100.0, 50.0, 10.0, 10.0, 0.05) for f in chunk.frames]  # low-score junk
        write_detections(run / "det" / "dets" / f"{chunk.chunk_id}.txt", rows)
    config = _config(tmp_path / "config.json")
    args = ["freeze", "--config", str(config), "--name", "synth", "--release-root", str(release),
            "--dets-run", str(run), "--base", str(tmp_path / "base")]  # fmt: skip
    baseline.main(args)
    common = ["--config", str(config), "--base", str(tmp_path / "base"), "--name", "synth",
              "--release-root", str(release), "--dets-run", str(run)]  # fmt: skip
    return tmp_path, run, args, common


def test_freeze_can_be_restarted_and_summarised(frozen, capsys):
    tmp_path, _, args, _ = frozen
    capsys.readouterr()
    baseline.main(args)
    assert "exists, skipping" in capsys.readouterr().out
    out = tmp_path / "BASELINE.md"
    baseline.main(["table", "--base", str(tmp_path / "base"), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "| det / iou | 100.00 | 100.00 | 100.00 | 0 |" in text
    assert "| det | " in text  # detection score
    assert "0101" not in text  # nothing per chunk
    assert "| oracle / iou | 100.00 | 100.00 | 100.00 | 0 |" in text


def test_oracle_can_be_added_to_a_frozen_split(frozen):
    tmp_path, _, args, common = frozen
    folder = tmp_path / "base" / "synth"
    shutil.rmtree(folder / "oracle")
    with pytest.raises(SystemExit, match="oracle baseline is missing"):
        compare.main([*common, "--tracker", "iou", "--out", str(tmp_path / "x")])
    before = (folder / "manifest.json").read_text(encoding="utf-8")
    release = args[args.index("--release-root") + 1]
    baseline.main(["oracle", "--name", "synth", "--release-root", release,
                   "--base", str(tmp_path / "base")])  # fmt: skip
    assert (folder / "oracle" / "iou.json").is_file()
    assert (folder / "manifest.json").read_text(encoding="utf-8") == before


def test_same_tracker_has_zero_difference_and_low_scores_are_filtered(frozen):
    tmp_path, run, _, common = frozen
    out = tmp_path / "same"
    compare.main([*common, "--tracker", "iou", "--out", str(out)])
    result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["det"]["iou"]
    assert result["IDF1_diff"] == 0 and result["IDF1_interval"] == [0.0, 0.0]
    assert (result["better"], result["worse"], result["same"]) == (0, 0, 2)
    assert result["verdict"] == "too few recordings"  # only two
    oracle = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["oracle"]["iou"]
    assert oracle["IDF1"] == 1 and oracle["IDF1_diff"] == 0
    assert "This is the tuning split" in (out / "comparison.md").read_text(encoding="utf-8")
    kept = read_rows(out / "det" / "dets" / "0101.txt")
    assert all(row[-1] >= 0.3 for items in kept.values() for row in items)

    # without the filter the junk boxes reach the tracker and it does worse
    out = tmp_path / "unfiltered"
    compare.main([*common, "--tracker", "iou", "--no-score-filter", "--out", str(out)])
    result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["det"]["iou"]
    assert result["IDF1_diff"] < 0 and result["worse"] == 2


def test_other_detections_are_refused(frozen):
    tmp_path, run, _, common = frozen
    path = run / "det" / "dets" / "0101.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("0.9", "0.8"), encoding="utf-8")
    with pytest.raises(SystemExit, match="checksum differs"):
        compare.main([*common, "--tracker", "iou", "--out", str(tmp_path / "x")])


def test_halves_keep_recordings_whole_and_ignore_chunk_order():
    recordings = {f"{n:03d}": f"rec{n % 35}" for n in range(140)}
    parts = baseline.halves(recordings)
    held = {recordings[c] for c in parts["holdout"]}
    tuned = {recordings[c] for c in parts["tune"]}
    assert (len(held), len(tuned)) == (17, 18) and not held & tuned
    assert sorted(parts["holdout"] + parts["tune"]) == sorted(recordings)
    assert baseline.halves(dict(reversed(list(recordings.items())))) == parts


def test_holdout_split_is_reported_in_two_halves(frozen):
    tmp_path, _, _, common = frozen
    config = tmp_path / "config.json"
    config.write_text(
        config.read_text(encoding="utf-8").replace('"tune"', '"holdout"'), encoding="utf-8"
    )
    out = tmp_path / "halves"
    compare.main([*common, "--tracker", "iou", "--out", str(out)])
    result = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert list(result) == ["det, holdout", "oracle, holdout", "det, tune", "oracle, tune"]
    assert result["det, tune"]["iou"]["verdict"] == "development only"
    assert result["det, holdout"]["iou"]["IDF1_diff"] == 0
    assert result["det, holdout"]["iou"]["HOTA_diff"] is None
    assert sum(result[key]["iou"]["chunks"] for key in result if key.startswith("det")) == 2
    only = tmp_path / "tune-only"
    compare.main([*common, "--tracker", "iou", "--half", "tune", "--out", str(only)])
    tuned = json.loads((only / "comparison.json").read_text(encoding="utf-8"))
    assert tuned == {key: result[key] for key in ("det, tune", "oracle, tune")}
    assert ", holdout (" not in (only / "comparison.md").read_text(encoding="utf-8")
    table = tmp_path / "BASELINE.md"
    baseline.main(["table", "--config", str(config), "--base", str(tmp_path / "base"),
                   "--out", str(table)])  # fmt: skip
    text = table.read_text(encoding="utf-8")
    assert "| detector / tracker | tune IDF1 | holdout IDF1 |" in text
    assert "0101" not in text


def test_half_is_refused_on_a_split_without_halves(frozen):
    tmp_path, _, _, common = frozen
    with pytest.raises(SystemExit, match="two halves"):
        compare.main([*common, "--tracker", "iou", "--half", "tune", "--out", str(tmp_path / "x")])


def _scores(per_chunk):
    scores = {}
    for name, (tp, fn, fp) in per_chunk.items():
        scores[name] = _row(tp, fn, fp)
    total = [sum(v[i] for v in per_chunk.values()) for i in range(3)]
    scores["COMBINED"] = _row(*total)
    return scores


def _row(tp, fn, fp):
    idf1 = 2 * tp / (2 * tp + fn + fp)
    return {"IDTP": tp, "IDFN": fn, "IDFP": fp, "IDF1": idf1, "HOTA": idf1, "MOTA": idf1, "IDSW": 0}


def test_verdicts_and_recording_clusters():
    chunks = [f"{n:02d}" for n in range(24)]
    recordings = {c: f"rec{n // 2}" for n, c in enumerate(chunks)}  # 12 recordings
    old = _scores({c: (50, 50, 50) for c in chunks})
    better = _scores({c: (60, 40, 40) for c in chunks})
    result = compare.compare_scores(better, old, recordings)
    assert result["recordings"] == 12 and result["verdict"] == "better"
    assert result["IDF1_diff"] == pytest.approx(0.1)
    assert compare.compare_scores(old, better, recordings)["verdict"] == "worse"
    mixed = _scores({c: (60, 40, 40) if n % 4 < 2 else (40, 60, 60) for n, c in enumerate(chunks)})
    assert compare.compare_scores(mixed, old, recordings)["verdict"] == "no clear difference"
    with pytest.raises(ValueError, match="same chunks"):
        compare.compare_scores(_scores({"00": (1, 1, 1)}), old, recordings)
