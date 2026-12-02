"""Tests for tracking from detection files and scoring the result."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import read_rows, write_detections, write_tracker
from trackan.data.release import load_release
from trackan.score.track import ScoreError, score
from trackan.track.run_tracker import main as track_main
from trackan.track.run_tracker import release_inputs


@pytest.fixture(name="release")
def synthetic_release(tmp_path):
    return make_release(tmp_path / "release")


def _write_dets(release, dets_dir, with_ids=False):
    """Write each chunk's GT boxes as MOT det files (optionally keeping official ids)."""
    for chunk in load_release(release, check=False):
        if with_ids:
            rows = [
                (f.number, b.track_id, b.x, b.y, b.w, b.h, 1.0)
                for f in chunk.frames
                for b in f.boxes
            ]
            write_tracker(dets_dir / f"{chunk.chunk_id}.txt", rows)
        else:
            rows = [(f.number, b.x, b.y, b.w, b.h, 1.0) for f in chunk.frames for b in f.boxes]
            write_detections(dets_dir / f"{chunk.chunk_id}.txt", rows)


def _args(release, dets, tracks, tracker="iou"):
    return [
        "--release-root", str(release),
        "--detections", str(dets),
        "--tracker", tracker,
        "--out", str(tracks),
    ]  # fmt: skip


def test_detection_files_to_tracks_to_score(tmp_path, release):
    dets, tracks = tmp_path / "dets", tmp_path / "tracks"
    _write_dets(release, dets)
    track_main(_args(release, dets, tracks))
    rows = read_rows(tracks / "0101.txt")
    assert sorted(rows) == list(range(1, 13))
    assert len({r[0] for items in rows.values() for r in items}) == 2  # two stable ids
    scores = score(tracks, "validate", release_roots=[release])
    assert scores["COMBINED"]["HOTA"] > 0.99
    assert scores["COMBINED"]["IDF1"] > 0.99
    assert scores["COMBINED"]["IDSW"] == 0


def test_oracle_from_release_matches_detection_files(tmp_path, release):
    oracle, via_files, dets = tmp_path / "oracle", tmp_path / "via_files", tmp_path / "dets"
    _write_dets(release, dets)
    track_main(
        ["--release-root", str(release), "--from-release", "--tracker", "iou", "--out", str(oracle)]
    )
    track_main(_args(release, dets, via_files))
    assert (oracle / "0101.txt").read_text() == (via_files / "0101.txt").read_text()


def test_image_sequence_mode_uses_image_size_and_det_files(tmp_path, release):
    dets, tracks = tmp_path / "dets", tmp_path / "tracks"
    _write_dets(release, dets)
    folder = release / "validate" / "0101" / "images"
    track_main(
        ["--sequence", f"0101={folder}", "--detections", str(dets), "--tracker", "iou",
         "--out", str(tracks)]
    )  # fmt: skip
    assert sorted(read_rows(tracks / "0101.txt")) == list(range(1, 13))


def test_passthrough_scores_externally_produced_ids(tmp_path, release):
    dets, tracks = tmp_path / "dets", tmp_path / "tracks"
    _write_dets(release, dets, with_ids=True)  # det files already carry track ids
    track_main(_args(release, dets, tracks, tracker="passthrough"))
    scores = score(tracks, "validate", release_roots=[release])
    assert scores["COMBINED"]["IDF1"] > 0.99


def test_rerun_needs_overwrite(tmp_path, release):
    dets, tracks = tmp_path / "dets", tmp_path / "tracks"
    _write_dets(release, dets)
    args = _args(release, dets, tracks)
    track_main(args)
    with pytest.raises(SystemExit, match="already exists"):
        track_main(args)
    track_main([*args, "--overwrite"])


def test_missing_detections_are_reported(tmp_path, release):
    with pytest.raises(SystemExit, match="missing detections"):
        track_main(_args(release, tmp_path / "none", tmp_path / "tracks"))


def test_score_names_missing_sequences(tmp_path, release):
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    write_tracker(tracks / "0101.txt", [(1, 1, 0, 0, 5, 5, 1.0)])
    with pytest.raises(ScoreError, match="0201"):
        score(tracks, "validate", release_roots=[release])


def test_frames_outside_the_sequence_are_rejected(tmp_path, release):
    dets = tmp_path / "dets"
    _write_dets(release, dets)
    write_detections(dets / "0101.txt", [(99, 0, 0, 5, 5, 1.0)])
    with pytest.raises(SystemExit, match="outside 1..12"):
        track_main(_args(release, dets, tmp_path / "tracks"))


def test_oracle_boxes_have_unit_confidence(release):
    seq = release_inputs([release], "validate", None, True)[0]
    assert seq.boxes[0].shape == (2, 5)
    assert np.all(seq.boxes[0][:, 4] == 1.0)


def test_truth_tracks_score_perfectly_even_with_missing_frames(tmp_path):
    from trackan.track.run_tracker import truth_tracks

    root = make_release(tmp_path / "gappy", frames=12)
    for image in sorted((root / "validate" / "0101" / "images").glob("*.jpg"))[1::3]:
        image.unlink()  # irregular gaps, like the competition data
    with pytest.warns(UserWarning):
        truth_tracks([root], "validate", tmp_path / "tracks")
        scores = score(tmp_path / "tracks", "validate", [root])
    assert scores["COMBINED"]["IDF1"] == 1.0 and scores["COMBINED"]["IDSW"] == 0


def test_clip_rows_keeps_boxes_inside_the_image():
    from trackan.track.run_tracker import clip_rows

    rows = [
        (1, 1, 10.0, 10.0, 20.0, 20.0, 0.9),  # inside: unchanged
        (1, 2, -5.0, 90.0, 20.0, 20.0, 0.8),  # sticks out left and bottom
        (1, 3, 200.0, 10.0, 20.0, 20.0, 0.7),  # entirely outside: dropped
    ]
    assert clip_rows(rows, [(100, 160)]) == [
        (1, 1, 10.0, 10.0, 20.0, 20.0, 0.9),
        (1, 2, 0, 90.0, 15.0, 10.0, 0.8),
    ]
