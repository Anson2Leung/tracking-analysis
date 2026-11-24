"""Convert FishTrack23 video or image-sequence folders and Dive CSV annotations to COCO data."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path


class ConversionError(ValueError):
    """Raised when the FishTrack23 input cannot be converted safely."""


@dataclass(frozen=True)
class MediaSource:
    """One MP4 or numbered image sequence and its matching annotation CSV."""

    split: str
    split_root: Path
    video_dir: Path
    video_path: Path | None
    image_dir: Path | None
    csv_path: Path

    @property
    def group(self) -> str:
        """Return the folder-level split group used to prevent frame leakage."""
        return self.video_dir.relative_to(self.split_root).as_posix()


@dataclass
class FrameAnnotations:
    """All annotated boxes and source indices for one media frame."""

    frame_id: str
    seconds: float
    sequence_index: int
    boxes: list[tuple[float, float, float, float]]


SPLIT_NAMES = {
    "train": "train2017",
    "val": "val2017",
    "test": "test2017",
}
SPLIT_ANNOTATIONS = {
    "train": "instances_train2017.json",
    "val": "instances_val2017.json",
    "test": "instances_test2017.json",
}
SEQUENCE_IMAGE_RE = re.compile(r"^frame(\d+)\.png$", re.IGNORECASE)


def _find_child(root: Path, names: set[str], required: bool) -> Path | None:
    matches = [p for p in root.iterdir() if p.is_dir() and p.name.lower() in names]
    if len(matches) > 1:
        raise ConversionError(f"{root}: multiple matching split folders: {matches}")
    if not matches:
        if required:
            raise ConversionError(f"{root}: expected a {', '.join(sorted(names))} folder")
        return None
    return matches[0]


def _csv_paths_under_auxiliary(video_dir: Path) -> list[Path]:
    auxiliary = video_dir / "auxiliary"
    return (
        sorted(
            p
            for p in auxiliary.rglob("*")
            if p.is_file() and p.suffix.lower() == ".csv" and ".ipynb_checkpoints" not in p.parts
        )
        if auxiliary.is_dir()
        else []
    )


def _csv_paths_for_source(video_dir: Path) -> list[Path]:
    """Find annotations in auxiliary/ and beside the source, preferring auxiliary copies."""
    auxiliary_csvs = _csv_paths_under_auxiliary(video_dir)
    auxiliary_stems = {path.stem.casefold() for path in auxiliary_csvs}
    direct_csvs = sorted(
        path
        for path in video_dir.glob("*.csv")
        if path.is_file() and ".ipynb_checkpoints" not in path.parts
    )
    direct_csvs = [path for path in direct_csvs if path.stem.casefold() not in auxiliary_stems]
    return auxiliary_csvs + direct_csvs


def _csv_for_source(video_dir: Path, source_name: str) -> Path:
    csv_paths = _csv_paths_for_source(video_dir)
    matching = [p for p in csv_paths if p.stem.casefold() == source_name.casefold()]
    if len(matching) == 1:
        return matching[0]
    if not matching and len(csv_paths) == 1:
        return csv_paths[0]
    if not csv_paths:
        raise ConversionError(f"{video_dir}: no CSV found under auxiliary/")
    raise ConversionError(
        f"{video_dir}: cannot uniquely match {source_name} to a CSV in auxiliary/"
    )


def _canonical_sibling_for_wrapper(video_dir: Path, split_root: Path) -> Path | None:
    """Return the annotated canonical folder for a `Video <name>.mp4/` wrapper."""
    name = video_dir.name
    prefix, suffix = "Video ", ".mp4"
    if (
        video_dir.parent != split_root
        or not name.casefold().startswith(prefix.casefold())
        or not name.casefold().endswith(suffix)
    ):
        return None

    canonical_dir = split_root / name[len(prefix) : -len(suffix)]
    if canonical_dir.is_dir() and _csv_paths_for_source(canonical_dir):
        return canonical_dir
    return None


def _contains_supported_media(directory: Path) -> bool:
    """Return whether a folder contains an MP4 or numbered PNG frame."""
    return any(
        path.is_file()
        and (
            path.suffix.lower() == ".mp4"
            or (
                path.parent.name.casefold() != "auxiliary"
                and SEQUENCE_IMAGE_RE.fullmatch(path.name)
            )
        )
        for path in directory.rglob("*")
    )


def discover_sources(split_root: Path, split: str) -> list[MediaSource]:
    """Find per-folder MP4s or frame PNG sequences and their auxiliary CSVs."""
    all_videos = sorted(
        p for p in split_root.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"
    )
    # VIAME downloads may also contain a flattened copy of the media and CSVs
    # directly in Train/ or Test/. Those files are not part of the canonical
    # per-video layout and have no adjacent auxiliary/ directory.
    videos = [path for path in all_videos if path.parent != split_root]
    videos_by_dir: dict[Path, list[Path]] = {}
    for video in videos:
        videos_by_dir.setdefault(video.parent, []).append(video)

    sequence_dirs: set[Path] = set()
    for path in split_root.rglob("*"):
        if (
            path.is_file()
            and path.parent != split_root
            and path.parent.name.casefold() != "auxiliary"
            and SEQUENCE_IMAGE_RE.fullmatch(path.name)
        ):
            sequence_dirs.add(path.parent)

    loose_csvs = [
        path for path in split_root.iterdir() if path.is_file() and path.suffix.lower() == ".csv"
    ]
    loose_video_count = len(all_videos) - len(videos)
    if loose_video_count or loose_csvs:
        print(
            f"{split}: ignoring {loose_video_count} root-level MP4 and "
            f"{len(loose_csvs)} root-level CSV files; using per-video folders"
        )

    sources = []
    used_csvs: set[Path] = set()
    ignored_duplicate_dirs: set[Path] = set()
    media_from_wrappers: set[Path] = set()
    for video in videos:
        source_dir = video.parent
        sibling_dir = _canonical_sibling_for_wrapper(video.parent, split_root)
        if sibling_dir:
            if _contains_supported_media(sibling_dir):
                ignored_duplicate_dirs.add(video.parent)
                continue
            source_dir = sibling_dir
            media_from_wrappers.add(video.parent)
            source_name = sibling_dir.name
        else:
            source_name = video.stem
        csv_path = _csv_for_source(source_dir, source_name)
        if csv_path in used_csvs:
            raise ConversionError(f"multiple media sources matched the same CSV: {csv_path}")
        used_csvs.add(csv_path)
        sources.append(MediaSource(split, split_root, source_dir, video, None, csv_path))

    # If a folder has both an MP4 and an extracted sequence, use the MP4 once.
    ignored_sequences_without_csv = 0
    for image_dir in sorted(sequence_dirs):
        source_dir = image_dir
        if (
            not _csv_paths_for_source(source_dir)
            and source_dir.parent != split_root
            and _csv_paths_for_source(source_dir.parent)
        ):
            source_dir = source_dir.parent
        wrapper_dir = source_dir
        if wrapper_dir.parent != split_root and wrapper_dir.parent.parent == split_root:
            wrapper_dir = wrapper_dir.parent
        if wrapper_dir in media_from_wrappers:
            continue
        sibling_dir = _canonical_sibling_for_wrapper(wrapper_dir, split_root)
        using_wrapper_media = False
        if sibling_dir:
            if _contains_supported_media(sibling_dir):
                ignored_duplicate_dirs.add(wrapper_dir)
                continue
            source_dir = sibling_dir
            using_wrapper_media = True
        if source_dir in videos_by_dir:
            continue
        if not _csv_paths_for_source(source_dir):
            # Some flattened VIAME entries are directories named like videos
            # and contain frame images, but their auxiliary/ folder is empty.
            ignored_sequences_without_csv += 1
            continue
        csv_path = _csv_for_source(source_dir, source_dir.name)
        if csv_path in used_csvs:
            raise ConversionError(f"multiple media sources matched the same CSV: {csv_path}")
        used_csvs.add(csv_path)
        sources.append(MediaSource(split, split_root, source_dir, None, image_dir, csv_path))
        if using_wrapper_media:
            media_from_wrappers.add(wrapper_dir)

    if ignored_sequences_without_csv:
        print(
            f"{split}: ignoring {ignored_sequences_without_csv} frame-sequence directories "
            "without CSV files under auxiliary/"
        )
    if ignored_duplicate_dirs:
        print(
            f"{split}: ignoring {len(ignored_duplicate_dirs)} duplicate Video <name>.mp4 "
            "directories with annotated canonical siblings"
        )
    if media_from_wrappers:
        print(
            f"{split}: using media from {len(media_from_wrappers)} Video <name>.mp4 "
            "directories with CSVs from canonical siblings"
        )

    if not sources:
        raise ConversionError(
            f"{split_root}: no per-folder MP4 videos or frame PNG sequences found"
        )

    all_csvs = {
        csv_path
        for directory in split_root.rglob("*")
        if directory.is_dir() and directory != split_root
        for csv_path in _csv_paths_for_source(directory)
    }
    unpaired = sorted(all_csvs - used_csvs)
    if unpaired:
        raise ConversionError(f"CSV files without a matching MP4 or frame sequence: {unpaired}")
    return sources


def _parse_timestamp(value: str) -> float | None:
    """Parse seconds, MM:SS, or HH:MM:SS timestamps from the CSV."""
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    parts = value.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 2:
        minutes, seconds = numbers
        return minutes * 60 + seconds
    hours, minutes, seconds = numbers
    return hours * 3600 + minutes * 60 + seconds


def read_annotations(csv_path: Path, *, sequence_order: bool = False) -> list[FrameAnnotations]:
    """Read the Dive CSV rows and group their pixel boxes by frame identifier."""
    try:
        lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ConversionError(f"could not read {csv_path}: {exc}") from exc
    comments = [line for line in lines if line.lstrip().startswith("#")]
    body = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not body:
        raise ConversionError(f"{csv_path}: no annotation rows found")

    fps = None
    for line in comments:
        match = re.search(r"\bfps\s*:\s*([0-9]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
        if match:
            fps = float(match.group(1))
            break
    if not sequence_order and fps is not None and fps <= 0:
        raise ConversionError(f"{csv_path}: metadata FPS must be positive")

    grouped: dict[str, FrameAnnotations] = {}
    for row_number, row in enumerate(csv.reader(io.StringIO("\n".join(body))), start=1):
        if len(row) < 7:
            raise ConversionError(f"{csv_path}: row {row_number} has fewer than 7 columns")
        frame_id = row[2].strip()
        if not frame_id:
            raise ConversionError(f"{csv_path}: row {row_number} has an empty frame identifier")
        frame = grouped.get(frame_id)
        seconds = _parse_timestamp(row[1])
        if sequence_order:
            # For extracted images, CSV group order is the authoritative frame index.
            seconds = frame.seconds if frame is not None else float(len(grouped))
        elif seconds is None:
            try:
                frame_number = float(frame_id)
            except ValueError as exc:
                raise ConversionError(
                    f"{csv_path}: row {row_number} has no usable timestamp or numeric frame ID"
                ) from exc
            if fps is None:
                raise ConversionError(
                    f"{csv_path}: row {row_number} needs a timestamp or an # metadata,fps value"
                )
            seconds = frame_number / fps
        if seconds < 0 or not math.isfinite(seconds):
            raise ConversionError(f"{csv_path}: row {row_number} has invalid timestamp {seconds}")
        try:
            x1, y1, x2, y2 = (float(value) for value in row[3:7])
        except ValueError as exc:
            raise ConversionError(f"{csv_path}: row {row_number} has a non-numeric box") from exc
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ConversionError(f"{csv_path}: row {row_number} has a non-finite box")

        if frame is None:
            frame = FrameAnnotations(frame_id, seconds, len(grouped) + 1, [])
            grouped[frame_id] = frame
        elif not math.isclose(frame.seconds, seconds, abs_tol=0.002):
            raise ConversionError(f"{csv_path}: frame {frame_id} has inconsistent timestamps")
        frame.boxes.append((x1, y1, x2, y2))

    return sorted(grouped.values(), key=lambda frame: (frame.seconds, frame.frame_id))


def _safe_frame_name(frame_id: str) -> str:
    """Return a filename-safe representation of the source frame identifier."""
    if re.fullmatch(r"\d+", frame_id):
        return f"{int(frame_id):012d}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", frame_id).strip("._") or "frame"


def split_training_sources(
    sources: list[MediaSource], val_fraction: float, seed: int
) -> tuple[list[MediaSource], list[MediaSource]]:
    """Split training media folders deterministically, never splitting frames."""
    groups = sorted({source.group for source in sources})
    if len(groups) < 2:
        raise ConversionError(
            "at least two training media folders are needed to create train and validation splits"
        )
    shuffled = groups.copy()
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, min(len(groups) - 1, int(round(len(groups) * val_fraction))))
    val_groups = set(shuffled[:val_count])
    train = [source for source in sources if source.group not in val_groups]
    val = [source for source in sources if source.group in val_groups]
    return train, val


def _extract_source(
    source: MediaSource,
    split: str,
    out_dir: Path,
    cv2,
    image_id_start: int,
    annotation_id_start: int,
) -> tuple[list[dict], list[dict], int, int]:
    """Load annotated frames and create COCO image/box records for one source."""
    frames = read_annotations(source.csv_path, sequence_order=source.video_path is None)
    capture = None
    sequence_paths: dict[int, Path] = {}
    if source.video_path is not None:
        capture = cv2.VideoCapture(str(source.video_path))
        if not capture.isOpened():
            raise ConversionError(f"could not open video: {source.video_path}")
        source_name = source.video_path.stem
    else:
        assert source.image_dir is not None
        for path in source.image_dir.iterdir():
            match = SEQUENCE_IMAGE_RE.fullmatch(path.name)
            if path.is_file() and match:
                index = int(match.group(1))
                if index in sequence_paths:
                    raise ConversionError(
                        f"{source.image_dir}: multiple PNG files have frame index {index}"
                    )
                sequence_paths[index] = path
        expected_indices = set(range(1, len(frames) + 1))
        actual_indices = set(sequence_paths)
        if actual_indices != expected_indices:
            missing = sorted(expected_indices - actual_indices)
            extra = sorted(actual_indices - expected_indices)
            raise ConversionError(
                f"{source.image_dir}: CSV has {len(frames)} frame groups but PNG sequence "
                f"indices do not match 1..{len(frames)} (missing={missing[:10]}, "
                f"extra={extra[:10]})"
            )
        source_name = source.video_dir.name

    split_name = SPLIT_NAMES[split]
    video_rel = source.video_dir.relative_to(source.split_root)
    image_subdir = video_rel / source_name
    image_dir = out_dir / split_name / image_subdir
    image_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict] = []
    annotations: list[dict] = []
    annotation_id = annotation_id_start
    image_id = image_id_start
    try:
        for frame in frames:
            if capture is not None:
                capture.set(cv2.CAP_PROP_POS_MSEC, frame.seconds * 1000)
                ok, image = capture.read()
                if not ok or image is None:
                    raise ConversionError(
                        f"{source.video_path}: could not extract annotated frame "
                        f"{frame.frame_id} at {frame.seconds:.3f} seconds"
                    )
            else:
                source_frame = sequence_paths.get(frame.sequence_index)
                if source_frame is None:
                    raise ConversionError(
                        f"{source.image_dir}: CSV frame group {frame.sequence_index} "
                        f"has no matching frame{frame.sequence_index:06d}.png"
                    )
                image = cv2.imread(str(source_frame))
                if image is None:
                    raise ConversionError(f"could not read image frame: {source_frame}")
            height, width = image.shape[:2]
            file_name = f"{_safe_frame_name(frame.frame_id)}.jpg"
            image_path = image_dir / file_name
            if not cv2.imwrite(str(image_path), image):
                raise ConversionError(f"could not write extracted frame: {image_path}")

            relative_image = (image_subdir / file_name).as_posix()
            images.append(
                {
                    "id": image_id,
                    "file_name": relative_image,
                    "width": int(width),
                    "height": int(height),
                    "video": source_name,
                    "frame_id": frame.frame_id,
                }
            )
            kept_boxes = 0
            for x1, y1, x2, y2 in frame.boxes:
                x1 = max(0.0, min(float(width), x1))
                y1 = max(0.0, min(float(height), y1))
                x2 = max(0.0, min(float(width), x2))
                y2 = max(0.0, min(float(height), y2))
                box_width, box_height = x2 - x1, y2 - y1
                if box_width <= 0 or box_height <= 0:
                    continue
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [x1, y1, box_width, box_height],
                        "area": box_width * box_height,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1
                kept_boxes += 1
            if kept_boxes == 0:
                images.pop()
                image_path.unlink(missing_ok=True)
                continue
            image_id += 1
    finally:
        if capture is not None:
            capture.release()
    return images, annotations, image_id, annotation_id


def convert_dataset(
    input_root: str | Path,
    output_root: str | Path,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Path]:
    """Convert FishTrack23 Train/Test roots into a YOLOX-compatible COCO tree."""
    input_root, output_root = Path(input_root), Path(output_root)
    if not input_root.is_dir():
        raise ConversionError(f"input root is not a directory: {input_root}")
    if not 0 < val_fraction < 1:
        raise ConversionError("--val-fraction must be greater than 0 and less than 1")
    try:
        import cv2
    except ImportError as exc:
        raise ConversionError(
            "OpenCV is required to read source media and write images; "
            "install opencv-python in the YOLOX environment"
        ) from exc

    train_root = _find_child(input_root, {"train"}, required=True)
    test_root = _find_child(input_root, {"test"}, required=True)
    val_root = _find_child(input_root, {"val", "valid", "validation"}, required=False)
    train_sources = discover_sources(train_root, "train")
    test_sources = discover_sources(test_root, "test")
    if val_root:
        val_sources = discover_sources(val_root, "val")
        train_sources, validation_sources = train_sources, val_sources
    else:
        train_sources, validation_sources = split_training_sources(
            train_sources, val_fraction, seed
        )
    by_split = {
        "train": train_sources,
        "val": validation_sources,
        "test": test_sources,
    }

    if output_root.exists() and any(output_root.iterdir()):
        raise ConversionError(
            f"output directory is not empty: {output_root}; choose a new directory"
        )
    (output_root / "annotations").mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for split, sources in by_split.items():
        images: list[dict] = []
        annotations: list[dict] = []
        image_id, annotation_id = 1, 1
        for source in sources:
            new_images, new_annotations, image_id, annotation_id = _extract_source(
                source, split, output_root, cv2, image_id, annotation_id
            )
            images.extend(new_images)
            annotations.extend(new_annotations)
        if not images:
            raise ConversionError(f"{split}: no annotated frames were extracted")
        data = {
            "info": {"description": "FishTrack23 converted for YOLOX", "version": "1.0"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "fish", "supercategory": "animal"}],
        }
        annotation_path = output_root / "annotations" / SPLIT_ANNOTATIONS[split]
        annotation_path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        written[split] = annotation_path
        print(
            f"{split}: {len(sources)} media sources, {len(images)} frames, "
            f"{len(annotations)} fish boxes -> {annotation_path}"
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", help="parent directory containing Train/ and Test/")
    parser.add_argument("--out", required=True, help="new output directory for YOLOX COCO data")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="fraction of Train video folders reserved for validation (default: 0.2)",
    )
    parser.add_argument("--seed", type=int, default=42, help="seed for the video-level split")
    args = parser.parse_args()
    try:
        convert_dataset(args.input_root, args.out, args.val_fraction, args.seed)
    except (ConversionError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
