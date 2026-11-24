"""Detectors for ``trackan.track.write_detections``: anything that turns one image into boxes.

A detector is an object with ``detect(image) -> boxes`` where ``image`` is a BGR
``(H, W, 3)`` uint8 array (what OpenCV reads) and ``boxes`` is an ``(N, 5)`` float array of
``x1, y1, x2, y2, score`` in *original image pixels*. Nothing else is required, so any model
can be plugged in. Select one by name (``yolox``) or ``package.module:factory``; a factory is
called as ``factory(**params)`` once and returns the detector::

    def factory(weights: str, device: str = "cpu", **params):
        return MyDetector(weights, device)

The built-in ``rfdetr`` detector wraps the ``rfdetr`` package (``--checkpoint`` is a file
trained by ``trackan.track.baseline.train_rfdetr``).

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

BUILTIN = ("yolox", "rfdetr")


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
        # The model class and class count are read from the checkpoint itself.
        self.model = rfdetr.RFDETR.from_checkpoint(checkpoint, **kwargs)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """BGR ``(H, W, 3)`` uint8 image -> ``(N, 5)`` ``x1, y1, x2, y2, score``."""
        height, width = image.shape[:2]
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        detections = self.model.predict(rgb, threshold=self.conf)
        return boxes_from_rfdetr(detections, height, width)


def boxes_from_rfdetr(detections, height: int, width: int) -> np.ndarray:
    """A ``supervision.Detections`` (``xyxy``, ``confidence``) to clipped ``(N, 5)`` boxes."""
    xyxy = np.asarray(getattr(detections, "xyxy", np.empty((0, 4))), dtype=float).reshape((-1, 4))
    if len(xyxy) == 0:
        return np.empty((0, 5))
    scores = getattr(detections, "confidence", None)
    scores = np.ones(len(xyxy)) if scores is None else np.asarray(scores, dtype=float)
    return clip_boxes(np.column_stack([xyxy, scores]), height, width)


def build_detector(spec: str, **params) -> object:
    """Build the detector named by ``spec``: ``yolox``, ``rfdetr`` or ``package.module:factory``."""
    if spec == "yolox":
        return YoloxDetector(**params)
    if spec == "rfdetr":
        return RfdetrDetector(**params)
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
