"""Adapters that present third-party MOT trackers through this repo's tracker interface.

A tracker here is any object with ``update(detections, image_hw, model_hw)`` returning targets
with ``.track_id``, ``.tlwh`` and ``.score`` (see ``trackan.track.trackers``). ``boxmot`` has its
own interface (``update(dets, frame) -> rows``), so :class:`BoxmotAdapter` converts between them.

Select it with ``--tracker boxmot:<name>``, for example ``boxmot:ocsort``, ``boxmot:bytetrack``
or ``boxmot:botsort``. Algorithm settings go in ``--tracker-param key=value`` and are passed to
``boxmot.create_tracker(name, **options)`` unchanged, so use boxmot's own option names, for
example ``--tracker-param max_lost_frames=60`` for BoT-SORT.

By default the trackers are motion-only: boxmot wants a frame argument, so a blank image of the
real size is passed, and BoT-SORT's camera-motion compensation and appearance (re-ID) matching
are switched off. Setting ``use_cmc`` or ``use_embeddings`` to true makes the adapter ask for the
real frames.

Re-ID: ``use_embeddings=true`` adds appearance matching. ``reid_model`` picks the model (a boxmot
model name or a weights file; default OSNet x0.25 trained on MSMT17, which is a *person* model) and
``reid_device`` the device, for example ``cuda:0``. Missing named weights are downloaded by boxmot.
A ``reid_model`` with ``megadescriptor`` in its name is loaded by ``trackan.track.reid_timm``
instead (MegaDescriptor, CC BY-NC 4.0).

boxmot is AGPL-3.0 licensed; install it with ``uv sync --extra trackers``.
"""

from __future__ import annotations

from functools import cache
from types import SimpleNamespace

import numpy as np

# Options that make a tracker motion-only, applied unless the caller sets them explicitly.
MOTION_ONLY_DEFAULTS: dict[str, dict] = {
    "botsort": {"use_cmc": False, "use_embeddings": False},
}


DEFAULT_REID_MODEL = "osnet-x0-25-msmt17"


@cache
def _reid_encoder(model: str, device: str | None):
    """One appearance model shared by every sequence (a new tracker is built for each)."""
    try:
        if "megadescriptor" in model.lower():
            from trackan.track.reid_timm import TimmEncoder

            return TimmEncoder(model, device=device)
        from boxmot.reid import ReIDConfig, create_reid_encoder

        return create_reid_encoder(ReIDConfig(model=model, device=device))
    except Exception as exc:  # boxmot raises many types: no network, missing package, bad file
        raise RuntimeError(f"cannot load re-ID model {model!r}: {exc}") from exc


class BoxmotAdapter:
    """One boxmot tracker behind the ``update(detections, image_hw, model_hw)`` interface."""

    def __init__(self, name: str, options: dict | None = None):
        try:
            import boxmot
        except ImportError as exc:
            raise RuntimeError(
                "boxmot is not installed; run `uv sync --extra trackers` "
                "(or `uv pip install boxmot` in the environment). boxmot is AGPL-3.0."
            ) from exc
        self.name = name
        self.options = {**MOTION_ONLY_DEFAULTS.get(name, {}), **(options or {})}
        settings = dict(self.options)
        model, device = settings.pop("reid_model", None), settings.pop("reid_device", None)
        if settings.get("use_embeddings"):
            settings["reid"] = _reid_encoder(str(model or DEFAULT_REID_MODEL), device)
        elif model or device:
            raise ValueError("reid_model and reid_device need use_embeddings=true")
        try:
            self.tracker = boxmot.create_tracker(name, **settings)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(
                f"boxmot cannot build tracker {name!r} with options {self.options}: {exc}"
            ) from exc
        self._blank: dict[tuple[int, int], np.ndarray] = {}
        self.needs_frames = bool(self.options.get("use_cmc") or self.options.get("use_embeddings"))

    def _frame(self, image_hw) -> np.ndarray:
        size = (int(image_hw[0]), int(image_hw[1]))
        if size not in self._blank:
            self._blank[size] = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        return self._blank[size]

    def update(self, detections, image_hw, model_hw, image=None):
        """Track one frame. ``detections`` rows are ``x1, y1, x2, y2, score`` (or YOLOX rows)."""
        dets = np.asarray(detections, dtype=float)
        dets = dets.reshape((-1, dets.shape[-1] if dets.ndim == 2 and dets.size else 5))
        scores = dets[:, 4] * dets[:, 5] if dets.shape[1] >= 7 else dets[:, 4]
        scale = min(model_hw[0] / float(image_hw[0]), model_hw[1] / float(image_hw[1]))
        # boxmot rows: x1, y1, x2, y2, conf, class (one class here)
        rows = np.column_stack([dets[:, :4] / scale, scores, np.zeros(len(dets))])
        frame = self._frame(image_hw) if image is None else image
        out = np.asarray(self.tracker.update(rows, frame), dtype=float)
        if out.size == 0:
            return []
        out = out.reshape((-1, out.shape[-1]))
        # boxmot output rows: x1, y1, x2, y2, track id, conf, class, detection index
        return [
            SimpleNamespace(
                track_id=int(row[4]) + 1,  # boxmot ids start at 0; MOT files use 1, 2, ...
                tlwh=(row[0], row[1], row[2] - row[0], row[3] - row[1]),
                score=float(row[5]),
            )
            for row in out
        ]


def boxmot_factory(name: str, options: dict | None = None):
    """Zero-argument callable building a fresh :class:`BoxmotAdapter` (one per sequence)."""
    return lambda: BoxmotAdapter(name, options)
