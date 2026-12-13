"""The team's ByteTrack (CDC-Challenge-2026, supervision 0.30.6) as a tracker for ``run_tracker``.

    python -m trackan.track.run_tracker --release-root ROOT --detections DETS \\
      --tracker trackan.track.team_bytetrack:factory --tracker-param threshold=0.65 --out OUT

Does what ``cdc.track.perframe.bytetrack_step`` does: one fresh ByteTrack per chunk with the
defaults of supervision (lost track buffer 30 at 30 fps, minimum matching threshold 0.8, minimum
consecutive frames 1), the activation ``threshold`` as the only setting you normally change, and
detections scoring ``min_score`` (0.1, as the team's detector keeps) or more. Each output box is the
detection that the track matched, so its score is that detection's score. Gap filling is a
post-processing step of the team and is in ``trackan.score.reproduce``, not here.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from trackan.track.sv_bytetrack import ByteTrack

MIN_SCORE = 0.1  # the lowest score the team's detector writes
MATCH = 0.8  # supervision's minimum_matching_threshold
LOST_TRACK_BUFFER = 30
MINIMUM_CONSECUTIVE_FRAMES = 1


class TeamByteTrack:
    """``update(detections, image_hw, model_hw)`` over the vendored ByteTrack."""

    def __init__(self, threshold: float, match: float = MATCH, min_score: float = MIN_SCORE):
        self.min_score = min_score
        self.tracker = ByteTrack(
            track_activation_threshold=threshold,
            lost_track_buffer=LOST_TRACK_BUFFER,
            minimum_matching_threshold=match,
            frame_rate=30,
            minimum_consecutive_frames=MINIMUM_CONSECUTIVE_FRAMES,
        )

    def update(self, detections, image_hw, model_hw):
        """Track one frame of ``x1, y1, x2, y2, score`` rows; returns the matched boxes."""
        dets = np.asarray(detections, dtype=float)
        dets = dets.reshape((-1, dets.shape[-1] if dets.ndim == 2 and dets.size else 5))
        scale = min(model_hw[0] / float(image_hw[0]), model_hw[1] / float(image_hw[1]))
        dets = dets[dets[:, 4] >= self.min_score]
        boxes, scores = dets[:, :4] / scale, dets[:, 4]
        out, ids = self.tracker.update(boxes, scores)
        taken: set[int] = set()
        targets = []
        for box, track_id in zip(np.asarray(out, float).reshape(-1, 4), ids, strict=True):
            # the output rows are input rows, so the score is the one of the same row
            same = np.nonzero((boxes == box).all(axis=1))[0]
            index = next(int(i) for i in same if int(i) not in taken)
            taken.add(index)
            targets.append(
                SimpleNamespace(
                    track_id=int(track_id),
                    tlwh=(box[0], box[1], box[2] - box[0], box[3] - box[1]),
                    score=float(scores[index]),
                )
            )
        return targets


def factory(fps: int, threshold=0.65, match=MATCH, min_score=MIN_SCORE, **_):
    """One fresh tracker per sequence; settings come from ``--tracker-param key=value``."""
    del fps  # the team's tracker runs at 30 fps for every chunk
    return TeamByteTrack(float(threshold), float(match), float(min_score))
