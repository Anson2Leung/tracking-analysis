"""Swappable trackers for ``trackan.track.run_tracker``, plus the loop that drives one.

A tracker is any object with ``update(detections, image_hw, model_hw)`` that returns
targets with ``.track_id``, ``.tlwh`` and ``.score``. ``detections`` is an ``(N, 5)``
array of ``x1, y1, x2, y2, score`` (an ``(N, 7)`` YOLOX array also works), ``image_hw``
is the real ``[height, width]`` and ``model_hw`` is the size the boxes are expressed in
(equal to ``image_hw`` when boxes are in original pixels). This is the surface
ByteTrack's ``BYTETracker`` already exposes, so it plugs in unchanged.

A tracker that needs pixels sets ``needs_frames = True`` and is then called as
``update(detections, image_hw, model_hw, image=frame)``, where ``frame`` is the real image as an
``(H, W, 3)`` uint8 array in **BGR** order (what OpenCV, boxmot and ByteTrack use). Frames are
read from disk only for trackers that ask. See ``trackan.track.template_tracker``.

Select a tracker by name (``bytetrack``, ``iou``, ``boxmot:<name>`` such as
``boxmot:ocsort``) or ``package.module:factory`` for your own. A factory is called as
``factory(fps=<int>, **params)`` and returns a *fresh* tracker, because every sequence needs
its own state::

    def factory(fps: int, **params):
        return MyTracker(...)
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

BUILTIN = ("bytetrack", "iou", "boxmot:<name>")


def load_bytetrack():
    """Import ByteTrack and work around NumPy aliases removed in NumPy 2."""
    import numpy as np

    for name, alias in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, alias)
    try:
        return importlib.import_module("yolox.tracker.byte_tracker").BYTETracker
    except ImportError as exc:
        raise RuntimeError(
            "ByteTrack's YOLOX package is unavailable. Install the official ByteTrack "
            "repository in the active environment (see 'Before you start' in the track README)."
        ) from exc


def load_frame(path: Path) -> np.ndarray:
    """Read an image as an ``(H, W, 3)`` uint8 array in BGR order."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    except OSError as exc:
        raise ValueError(f"cannot read frame {path}: {exc}") from exc
    return rgb[:, :, ::-1].copy()  # a contiguous copy, which OpenCV requires


def crops(image: np.ndarray, boxes) -> list[np.ndarray]:
    """The pixels of each ``x1, y1, x2, y2`` box, clipped to the image.

    Boxes are in original image pixels: if ``model_hw`` differs from ``image_hw``, divide the
    detections by the model scale first. A box with no area inside the image gives an empty array.
    """
    height, width = image.shape[:2]
    out = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape((-1, 4)):
        left, right = np.clip([np.floor(x1), np.ceil(x2)], 0, width).astype(int)
        top, bottom = np.clip([np.floor(y1), np.ceil(y2)], 0, height).astype(int)
        out.append(image[top : max(bottom, top), left : max(right, left)])
    return out


def track_sequence(
    paths: Sequence[Path],
    predictor: Callable[[Path], tuple[object | None, dict]],
    tracker: object,
    image_size: tuple[int, int],
) -> list[tuple[int, int, float, float, float, float, float]]:
    """Infer and track one ordered image sequence; return MOT writer rows."""
    rows = []
    for frame_number, path in enumerate(paths, start=1):
        detections, info = predictor(path)
        if info["height"] <= 0 or info["width"] <= 0:
            raise ValueError(f"{path}: predictor returned invalid image dimensions")
        if detections is None:
            # ByteTrack must advance on frames with no detections so tracks age correctly.
            import numpy as np

            detections = np.empty((0, 5), dtype=float)
        extra = {}
        if getattr(tracker, "needs_frames", False):
            image = load_frame(path)
            if image.shape[:2] != (info["height"], info["width"]):
                raise ValueError(
                    f"{path}: image is {image.shape[1]}x{image.shape[0]}, expected "
                    f"{info['width']}x{info['height']}"
                )
            extra["image"] = image
        targets = tracker.update(detections, [info["height"], info["width"]], image_size, **extra)
        for target in targets:
            x, y, width, height = map(float, target.tlwh)
            if target.track_id >= 0 and width > 0 and height > 0:
                rows.append(
                    (frame_number, int(target.track_id), x, y, width, height, float(target.score))
                )
    return rows


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


@dataclass
class _Track:
    track_id: int
    box: np.ndarray  # xyxy
    score: float
    missed: int = 0


class IouTracker:
    """Dependency-free baseline: Hungarian matching on IoU, no motion or appearance model.

    A detection is matched to a live track by maximum total IoU if that IoU is at least
    ``iou_thresh``; unmatched detections start new tracks and tracks unseen for more than
    ``max_age`` frames are dropped. Detections scoring below ``min_score`` are ignored.
    """

    def __init__(self, iou_thresh: float = 0.3, max_age: int = 30, min_score: float = 0.0):
        self.iou_thresh, self.max_age, self.min_score = iou_thresh, max_age, min_score
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections, image_hw, model_hw):
        """Match this frame's detections to live tracks and return the active targets."""
        dets = np.asarray(detections, dtype=float)
        dets = dets.reshape((-1, dets.shape[-1] if dets.ndim == 2 and dets.size else 5))
        if dets.shape[1] >= 7:  # YOLOX output: objectness * class confidence
            scores = dets[:, 4] * dets[:, 5]
        else:
            scores = dets[:, 4]
        scale = min(model_hw[0] / float(image_hw[0]), model_hw[1] / float(image_hw[1]))
        keep = scores >= self.min_score
        boxes, scores = dets[keep, :4] / scale, scores[keep]

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        if self._tracks and len(boxes):
            iou = _iou_matrix(np.asarray([t.box for t in self._tracks]), boxes)
            for ti, di in zip(*linear_sum_assignment(1.0 - iou), strict=True):
                if iou[ti, di] >= self.iou_thresh:
                    track = self._tracks[ti]
                    track.box, track.score, track.missed = boxes[di], float(scores[di]), 0
                    matched_tracks.add(int(ti))
                    matched_dets.add(int(di))
        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        # Only freshly matched or new tracks are reported, like ByteTrack's output.
        out = [t for t in self._tracks if t.missed == 0]
        for di in range(len(boxes)):
            if di not in matched_dets:
                track = _Track(self._next_id, boxes[di], float(scores[di]))
                self._next_id += 1
                self._tracks.append(track)
                out.append(track)
        return [
            SimpleNamespace(
                track_id=t.track_id,
                tlwh=(t.box[0], t.box[1], t.box[2] - t.box[0], t.box[3] - t.box[1]),
                score=t.score,
            )
            for t in out
        ]


def _bytetrack_factory(fps: int, track_thresh=0.5, track_buffer=30, match_thresh=0.8, **_):
    args = SimpleNamespace(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        mot20=False,
    )
    return load_bytetrack()(args, frame_rate=fps)


def _iou_factory(fps: int, iou_thresh=0.3, max_age=30, min_score=0.0, **_):
    del fps  # the IoU tracker has no motion model, so frame rate does not matter
    return IouTracker(iou_thresh=iou_thresh, max_age=max_age, min_score=min_score)


def tracker_factory(
    spec: str, fps: int = 30, options: dict | None = None, **params
) -> Callable[[], object]:
    """Return a zero-argument callable that builds a fresh tracker for ``spec``.

    ``spec`` is ``bytetrack``, ``iou``, ``boxmot:<name>`` or ``package.module:factory``.
    ``params`` are the shared command-line settings (ByteTrack and IoU flags); the built-ins
    ignore the ones they do not use, so one set of CLI options can serve every tracker.
    ``options`` are settings the user chose for *this* tracker (``--tracker-param``): they are
    merged over ``params`` for the built-ins and custom factories, and are the only settings a
    ``boxmot:`` tracker receives.
    """
    options = dict(options or {})
    if spec.startswith("boxmot:"):  # before the generic "module:factory" branch below
        from trackan.track.adapters import boxmot_factory

        name = spec.partition(":")[2]
        if not name:
            raise ValueError("boxmot tracker needs a name, for example boxmot:ocsort")
        return boxmot_factory(name, options)
    if spec == "bytetrack":
        build = _bytetrack_factory
    elif spec == "iou":
        build = _iou_factory
    elif ":" in spec:
        module_name, _, attr = spec.partition(":")
        try:
            build = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"cannot load tracker {spec!r}: {exc}") from exc
    else:
        names = ", ".join(BUILTIN)
        raise ValueError(f"unknown tracker {spec!r}; use {names} or package.module:factory")
    merged = {**params, **options}
    return lambda: build(fps=fps, **merged)
