# Vendored from supervision 0.30.6, supervision/tracker/byte_tracker/matching.py and the IOU
# branch of box_iou_batch in supervision/detection/utils/iou_and_nms.py (MIT, see LICENSE).
"""IoU costs, score fusion and thresholded linear assignment of the vendored ByteTrack."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from trackan.track.sv_bytetrack.single_object_track import STrack


def box_iou_batch(
    boxes_true: npt.NDArray[np.number], boxes_detection: npt.NDArray[np.number]
) -> npt.NDArray[np.float32]:
    """(N, M) IoU of xyxy boxes, computed in float64 and returned as float32."""
    # pylint: disable=too-many-locals
    x_min_true, y_min_true, x_max_true, y_max_true = boxes_true.T.astype(np.float64)
    x_min_det, y_min_det, x_max_det, y_max_det = boxes_detection.T.astype(np.float64)
    count_true, count_det = boxes_true.shape[0], boxes_detection.shape[0]

    if count_true == 0 or count_det == 0:
        return cast(npt.NDArray[np.float32], np.empty((count_true, count_det), dtype=np.float32))

    x_min_inter = np.empty((count_true, count_det), dtype=np.float64)
    x_max_inter = np.empty_like(x_min_inter)
    y_min_inter = np.empty_like(x_min_inter)
    y_max_inter = np.empty_like(x_min_inter)

    np.maximum(x_min_true[:, None], x_min_det[None, :], out=x_min_inter)
    np.minimum(x_max_true[:, None], x_max_det[None, :], out=x_max_inter)
    np.maximum(y_min_true[:, None], y_min_det[None, :], out=y_min_inter)
    np.minimum(y_max_true[:, None], y_max_det[None, :], out=y_max_inter)

    np.subtract(x_max_inter, x_min_inter, out=x_max_inter)  # inter_w
    np.subtract(y_max_inter, y_min_inter, out=y_max_inter)  # inter_h
    np.clip(x_max_inter, 0.0, None, out=x_max_inter)
    np.clip(y_max_inter, 0.0, None, out=y_max_inter)

    area_inter = x_max_inter * y_max_inter

    area_true = (x_max_true - x_min_true) * (y_max_true - y_min_true)
    area_det = (x_max_det - x_min_det) * (y_max_det - y_min_det)
    area_norm = area_true[:, None] + area_det[None, :] - area_inter

    out: npt.NDArray[np.float32] = np.zeros_like(area_inter, dtype=np.float32)
    np.divide(area_inter, area_norm, out=out, where=area_norm > 0)
    return out


def indices_to_matches(
    cost_matrix: npt.NDArray[np.float32], indices: npt.NDArray[np.int_], thresh: float
) -> tuple[npt.NDArray[np.int_], tuple[int, ...], tuple[int, ...]]:
    """Assigned pairs costing thresh or less, and the rows and columns left unmatched."""
    matched_cost = cost_matrix[tuple(zip(*indices, strict=True))]
    matched_mask = matched_cost <= thresh

    matches = indices[matched_mask]
    unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
    unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))
    return matches, unmatched_a, unmatched_b


def linear_assignment(
    cost_matrix: npt.NDArray[np.float32], thresh: float
) -> tuple[npt.NDArray[np.int_], tuple[int, ...], tuple[int, ...]]:
    """Match rows and columns without mutating the caller-owned cost matrix."""
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1])),
        )

    assignment_cost_matrix = cost_matrix.copy()
    assignment_cost_matrix[assignment_cost_matrix > thresh] = thresh + 1e-4
    row_ind, col_ind = linear_sum_assignment(assignment_cost_matrix)
    indices = np.column_stack((row_ind, col_ind))

    return indices_to_matches(cost_matrix, indices, thresh)


def iou_distance(
    atracks: list[STrack] | list[npt.NDArray[np.float32]],
    btracks: list[STrack] | list[npt.NDArray[np.float32]],
) -> npt.NDArray[np.float32]:
    """(N, M) 1 - IoU of two lists of tracks or xyxy boxes."""
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (
        len(btracks) > 0 and isinstance(btracks[0], np.ndarray)
    ):
        atlbrs = cast(list[npt.NDArray[np.float32]], atracks)
        btlbrs = cast(list[npt.NDArray[np.float32]], btracks)
    else:
        atlbrs = [track.tlbr for track in cast(list["STrack"], atracks)]
        btlbrs = [track.tlbr for track in cast(list["STrack"], btracks)]

    if len(atlbrs) == 0 or len(btlbrs) == 0:
        return cast(
            npt.NDArray[np.float32],
            np.empty((len(atlbrs), len(btlbrs)), dtype=np.float32),
        )

    ious = box_iou_batch(
        np.asarray(atlbrs, dtype=np.float32),
        np.asarray(btlbrs, dtype=np.float32),
    )
    cost_matrix = np.asarray(1 - ious, dtype=np.float32)
    return cost_matrix


def fuse_score(
    cost_matrix: npt.NDArray[np.float32], stracks: list[STrack]
) -> npt.NDArray[np.float32]:
    """IoU cost weighted by the detection scores, 1 - IoU * score."""
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([strack.score for strack in stracks], dtype=np.float32)
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    fuse_cost = np.asarray(1 - fuse_sim, dtype=np.float32)
    return fuse_cost
