"""Run YOLOX detections through ByteTrack and write MOTChallenge tracker files."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

from trackan.data.mot import write_detections, write_tracker
from trackan.track.sequences import image_paths, parse_sequence_arg
from trackan.track.trackers import load_bytetrack, track_sequence


def _build_runtime(args: argparse.Namespace):
    """Load the official YOLOX experiment, checkpoint, and preprocessing helpers."""
    tracker_class = load_bytetrack()
    try:
        import cv2
        import torch
        from yolox.data.data_augment import preproc
        from yolox.exp import get_exp
        from yolox.utils import postprocess
    except ImportError as exc:
        raise RuntimeError(
            "YOLOX inference dependencies are unavailable. Install the official ByteTrack "
            "repository and its requirements; see README.md."
        ) from exc

    exp = get_exp(args.exp_file)
    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.test_size is not None:
        exp.test_size = (args.test_size, args.test_size)
    device = torch.device(args.device)
    model = exp.get_model().to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    def predict(path: Path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"could not read image: {path}")
        height, width = image.shape[:2]
        processed, _ = preproc(
            image,
            exp.test_size,
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        )
        batch = torch.from_numpy(processed).unsqueeze(0).float().to(device)
        with torch.no_grad():
            detections = postprocess(model(batch), exp.num_classes, exp.test_conf, exp.nmsthre)[0]
        return detections, {"height": height, "width": width}

    return exp, predict, tracker_class


def detection_rows(
    frame_number: int, detections: object | None, info: dict, image_size: tuple[int, int]
) -> list[tuple[int, float, float, float, float, float]]:
    """Convert one frame of YOLOX output to (frame, x, y, w, h, conf) in original pixels.

    YOLOX boxes are in the resized input; ByteTrack rescales them by
    ``min(size_h / h, size_w / w)``, so the same factor is undone here. The score is
    objectness times class confidence when both columns are present.
    """
    if detections is None:
        return []
    array = detections.cpu().numpy() if hasattr(detections, "cpu") else detections
    import numpy as np

    array = np.asarray(array, dtype=float).reshape((-1, np.shape(array)[-1] if len(array) else 5))
    scale = min(image_size[0] / float(info["height"]), image_size[1] / float(info["width"]))
    rows = []
    for det in array:
        score = det[4] * det[5] if len(det) >= 7 else det[4]
        x1, y1, x2, y2 = det[:4] / scale
        rows.append((frame_number, x1, y1, x2 - x1, y2 - y1, float(score)))
    return rows


def run_sequences(
    sequences: Iterable[tuple[str, Path]],
    output_dir: str | Path,
    predictor: Callable[[Path], tuple[object | None, dict]],
    tracker_factory: Callable[[], object],
    image_size: tuple[int, int],
    overwrite: bool = False,
    detections_dir: str | Path | None = None,
) -> list[Path]:
    """Run each sequence with fresh tracker state and write one MOT file per sequence.

    With ``detections_dir`` the detector output of every sequence is also saved there as a
    MOT det file, so a tracker can be re-run later without running the detector again.
    """
    output_dir = Path(output_dir)
    sequences = list(sequences)
    names = [name for name, _ in sequences]
    if len(names) != len(set(names)):
        duplicate = next(name for name in names if names.count(name) > 1)
        raise ValueError(f"duplicate sequence name: {duplicate}")
    if any(not name or Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError("sequence names must be simple file names")
    output_paths = [output_dir / f"{name}.txt" for name in names]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{existing[0]} already exists; pass --overwrite to replace it")
    outputs = []
    for name, folder in sequences:
        sequence_predictor = predictor
        saved: list[tuple[int, float, float, float, float, float]] = []
        if detections_dir is not None:
            frame_counter = iter(range(1, 10**9))

            def sequence_predictor(path, frame_counter=frame_counter, saved=saved):
                detections, info = predictor(path)
                saved.extend(detection_rows(next(frame_counter), detections, info, image_size))
                return detections, info

        paths = image_paths(folder)
        rows = track_sequence(paths, sequence_predictor, tracker_factory(), image_size)
        outputs.append(write_tracker(output_dir / f"{name}.txt", rows))
        if detections_dir is not None:
            write_detections(Path(detections_dir) / f"{name}.txt", saved)
    if not outputs:
        raise ValueError("at least one sequence is required")
    return outputs


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence",
        action="append",
        required=True,
        type=parse_sequence_arg,
        metavar="NAME=IMAGE_DIRECTORY",
        help="ordered image directory; repeat once per independent video/chunk",
    )
    parser.add_argument("--out", required=True, help="directory for one MOT txt per sequence")
    parser.add_argument("--overwrite", action="store_true", help="replace existing sequence files")
    parser.add_argument(
        "--save-detections",
        metavar="DIR",
        help="also save YOLOX detections per sequence (MOT det files) for run_tracker",
    )
    parser.add_argument("--exp-file", required=True, help="YOLOX experiment Python file")
    parser.add_argument("--checkpoint", required=True, help="YOLOX checkpoint (.pth.tar)")
    parser.add_argument("--device", default="cpu", help="torch device, for example cpu or cuda:0")
    parser.add_argument("--fps", type=int, default=30, help="sequence frame rate")
    parser.add_argument("--conf", type=float, help="YOLOX test confidence threshold")
    parser.add_argument("--nms", type=float, help="YOLOX NMS threshold")
    parser.add_argument("--test-size", type=int, help="square YOLOX inference size")
    parser.add_argument("--track-thresh", type=float, default=0.5)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--match-thresh", type=float, default=0.8)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")

    exp, predictor, tracker_class = _build_runtime(args)

    def make_tracker():
        tracker_args = SimpleNamespace(
            track_thresh=args.track_thresh,
            track_buffer=args.track_buffer,
            match_thresh=args.match_thresh,
            mot20=False,
        )
        return tracker_class(tracker_args, frame_rate=args.fps)

    outputs = run_sequences(
        args.sequence,
        args.out,
        predictor,
        make_tracker,
        exp.test_size,
        overwrite=args.overwrite,
        detections_dir=args.save_detections,
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
