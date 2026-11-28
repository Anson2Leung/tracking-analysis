"""Side-by-side ground truth vs tracker drawings for one chunk."""

import pytest
from _synth_release import HEIGHT, WIDTH, make_release
from PIL import Image

from trackan.data.mot import write_tracker
from trackan.data.release import load_release
from trackan.track import visualize


@pytest.fixture
def run(tmp_path):
    """A synthetic release plus a run folder with one tracker's output for chunk 0101."""
    root = make_release(tmp_path / "release", frames=6)
    run_dir = tmp_path / "run"
    rows = [(n, 1, 10 + 3 * n, 20, 24, 16, 0.9) for n in range(1, 7)]
    write_tracker(run_dir / "rfdetr" / "tracks" / "boxmot_bytetrack" / "0101.txt", rows)
    return root, run_dir


def _args(root, run_dir, *extra):
    return [
        str(run_dir),
        "--release-root",
        str(root),
        "--detector",
        "rfdetr",
        "--tracker",
        "boxmot:bytetrack",
        *extra,
    ]


def test_load_release_can_load_one_chunk(tmp_path):
    root = make_release(tmp_path / "release")
    assert [c.chunk_id for c in load_release(root, split="validate", chunk_ids=["0201"])] == [
        "0201"
    ]


def test_draws_one_png_per_frame_side_by_side(run):
    root, run_dir = run
    visualize.main(_args(root, run_dir, "--chunk", "0101", "--no-video"))
    out = run_dir / "viz" / "rfdetr_boxmot_bytetrack_0101"
    frames = sorted(out.glob("frame_*.png"))
    assert len(frames) == 6
    with Image.open(frames[0]) as image:
        assert image.width > 2 * WIDTH and image.height > HEIGHT


def test_frame_range_and_list(run, capsys):
    root, run_dir = run
    visualize.main(_args(root, run_dir, "--chunk", "0101", "--frames", "2-3", "--no-video"))
    out = run_dir / "viz" / "rfdetr_boxmot_bytetrack_0101"
    assert [p.name for p in sorted(out.glob("*.png"))] == ["frame_0002.png", "frame_0003.png"]
    visualize.main(_args(root, run_dir, "--list"))
    assert "0101" in capsys.readouterr().out


def test_unknown_tracker_names_the_available_ones(run):
    root, run_dir = run
    argv = _args(root, run_dir, "--chunk", "0101")
    argv[argv.index("boxmot:bytetrack")] = "boxmot:ocsort"
    with pytest.raises(SystemExit, match="boxmot_bytetrack"):
        visualize.main(argv)
