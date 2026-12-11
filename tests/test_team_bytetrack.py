"""The team's ByteTrack as a tracker, chunk selection and the team's detector reading files."""
# pylint: disable=missing-function-docstring

import numpy as np
import pytest
from _synth_release import make_release

from trackan.data.mot import read_rows, write_detections
from trackan.data.release import load_release
from trackan.track import run_tracker
from trackan.track import write_detections as detect_cli
from trackan.track.sequences import release_chunks
from trackan.track.sv_bytetrack import ByteTrack
from trackan.track.team_bytetrack import TeamByteTrack, factory


def _frames(seed: int, n: int = 40):
    """Detections of two moving fish with misses, weak boxes and a stray box, per frame."""
    rng = np.random.default_rng(seed)
    out = []
    for f in range(n):
        rows = []
        for x0, y0 in ((10, 20), (200, 90)):
            if rng.random() > 0.15:
                x, y = x0 + 3 * f + rng.normal(0, 1), y0 + rng.normal(0, 1)
                rows.append((x, y, x + 24, y + 16, rng.uniform(0.2, 0.99)))
        if rng.random() > 0.5:
            rows.append((300.0, 40.0, 320.0, 60.0, rng.uniform(0.05, 0.5)))
        out.append(np.array(rows, dtype=float).reshape(-1, 5))
    return out


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.65])
def test_adapter_matches_the_vendored_tracker_frame_by_frame(threshold):
    """The team's ``bytetrack_step`` applied to detections of 0.1 and up."""
    direct = ByteTrack(
        track_activation_threshold=threshold, minimum_matching_threshold=0.8, frame_rate=30
    )
    adapter = TeamByteTrack(threshold)
    for seed_frame in _frames(0):
        kept = seed_frame[seed_frame[:, 4] >= 0.1]
        want_boxes, want_ids = direct.update(kept[:, :4], kept[:, 4])
        got = adapter.update(seed_frame, (200, 400), (200, 400))
        assert [t.track_id for t in got] == want_ids.tolist()
        for target, box in zip(got, want_boxes, strict=True):
            assert target.tlwh == pytest.approx((box[0], box[1], box[2] - box[0], box[3] - box[1]))
            assert target.score >= 0.1


def test_scores_are_those_of_the_matched_detections():
    tracker = TeamByteTrack(0.5)
    dets = np.array([[10, 10, 40, 30, 0.9], [100, 50, 130, 70, 0.7]], dtype=float)
    got = tracker.update(dets, (200, 400), (200, 400))
    assert sorted(t.score for t in got) == [0.7, 0.9]


def test_empty_frames_do_not_stop_the_tracker():
    tracker = TeamByteTrack(0.5)
    box = np.array([[10, 10, 40, 30, 0.9]], dtype=float)
    first = tracker.update(box, (100, 100), (100, 100))
    assert tracker.update(np.empty((0, 5)), (100, 100), (100, 100)) == []
    again = tracker.update(box, (100, 100), (100, 100))
    assert [t.track_id for t in first] == [t.track_id for t in again] == [1]


def test_factory_ignores_the_frame_rate_and_reads_options():
    tracker = factory(60, threshold="0.55", match=0.9)
    assert tracker.tracker.track_activation_threshold == 0.55
    assert tracker.tracker.minimum_matching_threshold == 0.9
    assert tracker.tracker.max_time_lost == 30


def test_chunk_selection_in_every_stage(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"), ("02", "01")), frames=10)
    assert [name for name, _ in release_chunks([release], "validate", chunk_ids=["0201"])] == [
        "0201"
    ]
    with pytest.raises(ValueError, match="0999"):
        release_chunks([release], "validate", chunk_ids=["0201", "0999"])
    for chunk in load_release(release, check=False):
        rows = [(f.number, b.x, b.y, b.w, b.h, 0.9) for f in chunk.frames for b in f.boxes]
        write_detections(tmp_path / "dets" / f"{chunk.chunk_id}.txt", rows)
    run_tracker.main(
        ["--release-root", str(release), "--split", "validate", "--detections",
         str(tmp_path / "dets"), "--tracker", "trackan.track.team_bytetrack:factory",
         "--chunks", "0101", "--out", str(tmp_path / "tracks")]
    )  # fmt: skip
    assert [p.name for p in (tmp_path / "tracks").glob("*.txt")] == ["0101.txt"]
    assert len(read_rows(tmp_path / "tracks" / "0101.txt")) == 10


def test_a_detector_that_reads_files_is_given_batches(tmp_path):
    release = make_release(tmp_path / "release", chunks=(("01", "01"),), frames=10)

    class Stub:
        wants_paths, batch = True, 4
        calls: list[int] = []

        def detect_paths(self, paths):
            self.calls.append(len(paths))
            return [np.array([[1.0, 2.0, 11.0, 12.0, 0.8]]) for _ in paths]

    stub = Stub()
    ((name, paths),) = release_chunks([release], "validate")
    rows = detect_cli.detect_sequence(stub, paths)
    assert stub.calls == [4, 4, 2] and len(rows) == 10
    assert rows[0] == (1, 1.0, 2.0, 10.0, 10.0, 0.8) and name == "0101"
