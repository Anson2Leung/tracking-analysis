"""A starting point for your own tracker: copy this file and change it.

It receives every frame, cuts out the detected fish and otherwise behaves exactly like the
built-in IoU tracker, so its scores must equal the ``iou`` row until you change it. Like ``iou``
it keeps every detection by default: compare with the same cut-off for both
(``--tracker-param min_score=0.3`` matches the recorded baselines).

    python -m trackan.track.run_tracker --release-root ROOT --detections DETS \\
      --tracker trackan.track.template_tracker:factory --out OUT
"""

from __future__ import annotations

import numpy as np

from trackan.track.trackers import IouTracker, crops


class TemplateTracker(IouTracker):
    """IoU matching, with the image and the per-detection crops at hand."""

    needs_frames = True  # without this, update() is not given the image

    def update(self, detections, image_hw, model_hw, image=None):
        """Track one frame; ``image`` is the BGR frame, ``detections`` x1, y1, x2, y2, score."""
        if image is None:
            raise ValueError("TemplateTracker needs the frame: call update(..., image=frame)")
        dets = np.asarray(detections, dtype=float)
        dets = dets.reshape((-1, dets.shape[-1] if dets.ndim == 2 and dets.size else 5))
        scale = min(model_hw[0] / float(image_hw[0]), model_hw[1] / float(image_hw[1]))
        patches = crops(image, dets[:, :4] / scale)  # one per detection, in the same order
        # YOUR MODEL GOES HERE: embed `patches`, or look at the whole `image`, and use the
        # result when matching detections to tracks (see IouTracker.update for the matching).
        del patches
        return super().update(detections, image_hw, model_hw)


def factory(fps: int, iou_thresh=0.3, max_age=30, min_score=0.0, **_):
    """One fresh tracker per sequence; settings come from ``--tracker-param key=value``."""
    del fps
    return TemplateTracker(iou_thresh=iou_thresh, max_age=max_age, min_score=min_score)
