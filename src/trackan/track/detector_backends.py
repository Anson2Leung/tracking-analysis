"""Detectors for ``trackan.track.write_detections``: anything that turns one image into boxes.

A detector is an object with ``detect(image) -> boxes`` where ``image`` is a BGR
``(H, W, 3)`` uint8 array (what OpenCV reads) and ``boxes`` is an ``(N, 5)`` float array of
``x1, y1, x2, y2, score`` in *original image pixels*. Nothing else is required, so any model
can be plugged in. Select one by name (``yolox``) or ``package.module:factory``; a factory is
called as ``factory(**params)`` once and returns the detector::

    def factory(weights: str, device: str = "cpu", **params):
        return MyDetector(weights, device)

The built-in ``rfdetr`` detector wraps the ``rfdetr`` package (``--checkpoint`` is a file
trained by ``trackan.track.baseline.train_rfdetr``), and ``yolo26`` wraps ``ultralytics``.
The ``rfdetr_team`` detector runs the team's RF-DETR-L the way ``cdc.detect.perframe.detect`` does
(whole frames at 864 px, batches of 8, scores of 0.1 and up, boxes not clipped); it reads the image
files itself, with PIL, so the pixels are the team's.
Any detector can run on overlapping tiles: give ``tile`` (pixels) to :func:`build_detector`.

The built-in ``yolox`` detector uses the Megvii YOLOX package (the one used for training) with
the same preprocessing as its evaluation, so it sees the same inputs as at training time. It
does not import any tracker, so it runs in the training environment.
"""

from __future__ import annotations

import importlib
import pickle
import sys
from collections.abc import Callable

import numpy as np

BUILTIN = ("yolox", "rfdetr", "yolo26", "rfdetr_team")


def parse_value(text: str) -> int | float | bool | str:
    """Parse a ``--param`` value: int, float, true/false, otherwise the string itself."""
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def boxes_from_yolox(output, ratio: float) -> np.ndarray:
    """YOLOX ``postprocess`` rows to ``(N, 5)`` ``x1, y1, x2, y2, score`` in original pixels.

    Rows are ``x1, y1, x2, y2, objectness, class confidence, class`` in the resized input, so
    boxes are divided by the resize ratio and the score is objectness times class confidence.
    """
    if output is None:
        return np.empty((0, 5))
    rows = output.detach().cpu().numpy() if hasattr(output, "detach") else np.asarray(output)
    rows = np.asarray(rows, dtype=float)
    if rows.size == 0:
        return np.empty((0, 5))
    rows = rows.reshape((-1, rows.shape[-1]))
    scores = rows[:, 4] * rows[:, 5] if rows.shape[1] >= 7 else rows[:, 4]
    return np.column_stack([rows[:, :4] / ratio, scores])


def clip_boxes(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Clip ``x1, y1, x2, y2`` to the image and drop boxes left with no area."""
    if len(boxes) == 0:
        return boxes
    boxes = boxes.copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]


def load_checkpoint(path: str):
    """Load a checkpoint on the CPU, falling back to full unpickling when it needs it.

    PyTorch 2.6+ defaults to ``weights_only=True``, which rejects YOLOX checkpoints because
    they also store NumPy scalars (for example ``best_ap``). Such a checkpoint is retried with
    ``weights_only=False``, which can run code from the file: only use checkpoints you trained
    or otherwise trust.
    """
    import torch

    try:
        return torch.load(path, map_location="cpu")
    except pickle.UnpicklingError:
        print(
            f"note: {path} needs full unpickling (weights_only=False); load only trusted files",
            file=sys.stderr,
        )
        return torch.load(path, map_location="cpu", weights_only=False)


class YoloxDetector:
    """Megvii YOLOX detector built from an experiment file and a checkpoint."""

    def __init__(
        self,
        exp_file: str,
        checkpoint: str,
        device: str = "cpu",
        conf: float | None = None,
        nms: float | None = None,
        test_size: int | None = None,
        fp16: bool = False,
        **_,
    ):
        try:
            import torch
            from yolox.data.data_augment import ValTransform
            from yolox.exp import get_exp
            from yolox.utils import postprocess
        except ImportError as exc:
            raise RuntimeError(
                "YOLOX is not importable. Run in the training environment with the YOLOX "
                "checkout on PYTHONPATH (for example PYTHONPATH=/home/ansonl32/YOLOX)."
            ) from exc
        exp = get_exp(exp_file)
        self.conf = exp.test_conf if conf is None else conf
        self.nms = exp.nmsthre if nms is None else nms
        self.test_size = exp.test_size if test_size is None else (test_size, test_size)
        self.num_classes = exp.num_classes
        self.device = torch.device(device)
        self.fp16 = fp16
        self._torch, self._postprocess = torch, postprocess
        # Same transform as YOLOX's evaluation and demo: no mean/std normalization.
        self._preproc = ValTransform(legacy=False)

        model = exp.get_model()
        state = load_checkpoint(checkpoint)
        model.load_state_dict(state["model"])
        model.to(self.device).eval()
        if fp16:
            model.half()
        self.model = model

    def detect(self, image: np.ndarray) -> np.ndarray:
        torch = self._torch
        height, width = image.shape[:2]
        ratio = min(self.test_size[0] / height, self.test_size[1] / width)
        tensor, _ = self._preproc(image, None, self.test_size)
        tensor = torch.from_numpy(tensor).unsqueeze(0).float().to(self.device)
        if self.fp16:
            tensor = tensor.half()
        with torch.no_grad():
            output = self._postprocess(
                self.model(tensor), self.num_classes, self.conf, self.nms, class_agnostic=True
            )[0]
        return clip_boxes(boxes_from_yolox(output, ratio), height, width)


class RfdetrDetector:
    """RF-DETR detector loaded from a checkpoint trained with ``train_rfdetr``.

    RF-DETR has no NMS and no objectness, so ``score`` is the class probability of each
    query. ``conf`` is a floor; keep it low (0.05) and let the tracker choose its threshold.
    """

    def __init__(
        self,
        checkpoint: str,
        device: str | None = None,
        conf: float | None = None,
        trust_checkpoint: bool = False,
        **_,
    ):
        try:
            import rfdetr
        except ImportError as exc:
            raise RuntimeError(
                "rfdetr is not importable. Run in the training environment "
                "(uv sync --extra detect)."
            ) from exc
        self.conf = 0.05 if conf is None else conf
        kwargs = {"device": device} if device else {}
        if trust_checkpoint:  # full unpickling, which Lightning .ckpt files need
            kwargs["trust_checkpoint"] = True
        # The model class and class count are read from the checkpoint itself.
        self.model = rfdetr.RFDETR.from_checkpoint(checkpoint, **kwargs)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """BGR ``(H, W, 3)`` uint8 image -> ``(N, 5)`` ``x1, y1, x2, y2, score``."""
        height, width = image.shape[:2]
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        detections = self.model.predict(rgb, threshold=self.conf)
        return boxes_from_rfdetr(detections, height, width)


class RfdetrTeamDetector:
    """The team's RF-DETR-L: ``cdc.detect.perframe.train.build_model`` and ``detect.detect_chunk``.

    The checkpoint is a ``.pth`` from ``cdc.detect.perframe.train`` (``perframe_heldout.pth`` or
    a fold's ``last_ema.pth``). It sees whole frames, predicts with ``threshold=0.0`` in batches
    of ``batch`` and keeps scores of ``min_score`` or more. Boxes are not clipped, as in the team's
    npz files; the tracker and the scorer deal with boxes outside the image.
    """

    wants_paths = True  # write_detections gives image file paths, in batches of ``batch``
    layout = {"num_classes": 1, "resolution": 864, "positional_encoding_size": 54}
    patch = 16

    def __init__(
        self,
        checkpoint: str,
        device: str | None = None,
        min_score: float = 0.1,
        batch: int = 8,
        **_,
    ):
        try:
            import rfdetr
        except ImportError as exc:
            raise RuntimeError(
                "rfdetr is not importable. Run in the environment made by "
                "scripts/setup_detx_env.sh."
            ) from exc
        where = {"device": device} if device else {}
        self.model = rfdetr.RFDETRLarge(pretrain_weights=str(checkpoint), **self.layout, **where)
        config = self.model.model_config
        got = (config.num_classes, config.resolution, config.positional_encoding_size)
        if (*got, config.patch_size) != (*self.layout.values(), self.patch):
            raise ValueError(f"model layout {got} is not the team's RF-DETR-L layout")
        self.min_score, self.batch = min_score, batch

    def detect_paths(self, paths) -> list[np.ndarray]:
        """Image files -> one ``(N, 5)`` ``x1, y1, x2, y2, score`` array per file."""
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        found = self.model.predict(images, threshold=0.0, include_source_image=False)
        found = found if isinstance(found, list) else [found]
        out = []
        for d in found:
            keep = np.asarray(d.confidence) >= self.min_score
            xyxy = np.asarray(d.xyxy, float).reshape((-1, 4))[keep]
            out.append(np.column_stack([xyxy, np.asarray(d.confidence, float)[keep]]))
        return out


def boxes_from_rfdetr(detections, height: int, width: int) -> np.ndarray:
    """A ``supervision.Detections`` (``xyxy``, ``confidence``) to clipped ``(N, 5)`` boxes."""
    xyxy = np.asarray(getattr(detections, "xyxy", np.empty((0, 4))), dtype=float).reshape((-1, 4))
    if len(xyxy) == 0:
        return np.empty((0, 5))
    scores = getattr(detections, "confidence", None)
    scores = np.ones(len(xyxy)) if scores is None else np.asarray(scores, dtype=float)
    return clip_boxes(np.column_stack([xyxy, scores]), height, width)


class Yolo26Detector:
    """Ultralytics YOLO26 detector, using its one-to-many head with NMS."""

    def __init__(
        self,
        checkpoint: str,
        device: str | None = None,
        conf: float | None = None,
        nms: float | None = None,
        test_size: int | None = None,
        max_det: int = 300,
        **_,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not importable. Run in the environment made by "
                "scripts/setup_detx_env.sh."
            ) from exc
        self.model = YOLO(checkpoint)  # unpickles the file: only load checkpoints you trust
        self.options = {
            "conf": 0.05 if conf is None else conf,
            "iou": 0.7 if nms is None else nms,
            "imgsz": 960 if test_size is None else test_size,
            "max_det": max_det,
            "verbose": False,
        }
        if device:
            self.options["device"] = device

    def detect(self, image: np.ndarray) -> np.ndarray:
        """BGR ``(H, W, 3)`` uint8 image -> ``(N, 5)`` ``x1, y1, x2, y2, score``."""
        boxes = self.model.predict(image, **self.options)[0].boxes.cpu().numpy()
        if len(boxes.conf) == 0:
            return np.empty((0, 5))
        height, width = image.shape[:2]
        return clip_boxes(np.column_stack([boxes.xyxy, boxes.conf]).astype(float), height, width)


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Left (or top) edges of tiles covering ``length``; the last one ends at the edge."""
    if length <= tile:
        return [0]
    step = max(1, round(tile * (1 - overlap)))
    return sorted({min(start, length - tile) for start in range(0, length - tile + step, step)})


def merge_tiles(boxes: np.ndarray, source: np.ndarray, threshold: float) -> np.ndarray:
    """Drop boxes that repeat a higher-scoring box from *another* tile.

    The overlap is measured against the smaller box, so that the cut-off part of a fish at a
    tile edge is removed too. Boxes from the same tile are never compared.
    """
    order = np.argsort(-boxes[:, 4], kind="stable")
    boxes, source = boxes[order], source[order]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    for i in range(len(boxes)):
        kept = np.array(keep, dtype=int)
        kept = kept[source[kept] != source[i]]
        low = np.maximum(boxes[kept, :2], boxes[i, :2])
        high = np.minimum(boxes[kept, 2:4], boxes[i, 2:4])
        inter = np.clip(high - low, 0, None).prod(axis=1)
        if not (inter / np.maximum(np.minimum(areas[kept], areas[i]), 1e-12) > threshold).any():
            keep.append(i)
    return boxes[keep]


class TiledDetector:
    """Run a detector on overlapping square tiles and merge the boxes."""

    def __init__(self, detector, tile: int, overlap: float = 0.2, merge: float = 0.5):
        if tile <= 0 or not 0 <= overlap < 1:
            raise ValueError("tile must be positive and overlap in [0, 1)")
        self.detector, self.tile, self.overlap, self.merge = detector, tile, overlap, merge

    def detect(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        found, source = [], []
        index = 0
        for top in tile_starts(height, self.tile, self.overlap):
            for left in tile_starts(width, self.tile, self.overlap):
                boxes = self.detector.detect(image[top : top + self.tile, left : left + self.tile])
                found.append(boxes + np.array([left, top, left, top, 0.0]))
                source += [index] * len(boxes)
                index += 1
        boxes = np.concatenate(found).reshape((-1, 5))
        return merge_tiles(boxes, np.array(source, dtype=int), self.merge) if len(boxes) else boxes


def build_detector(spec: str, **params) -> object:
    """Build ``yolox``, ``rfdetr``, ``yolo26`` or ``package.module:factory``.

    With ``tile`` (and optionally ``tile_overlap``) the detector runs on tiles of that size.
    """
    tile, overlap = params.pop("tile", None), params.pop("tile_overlap", 0.2)
    if tile:
        return TiledDetector(build_detector(spec, **params), tile, overlap)
    if spec == "yolo26":
        return Yolo26Detector(**params)
    if spec == "yolox":
        return YoloxDetector(**params)
    if spec == "rfdetr":
        return RfdetrDetector(**params)
    if spec == "rfdetr_team":
        return RfdetrTeamDetector(**params)
    if ":" in spec:
        module_name, _, attr = spec.partition(":")
        try:
            factory: Callable[..., object] = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"cannot load detector {spec!r}: {exc}") from exc
        return factory(**params)
    raise ValueError(
        f"unknown detector {spec!r}; use {', '.join(BUILTIN)} or package.module:factory"
    )
