# Reference copy for cross-checking our scorers. Not used by the pipeline.
#
# Source: uh-cdc-challenge/CDC-Challenge-2026, src/cdc/score/doc04.py (blob 3b04240, last changed in
# commit b7f4b10; identical on main, submit/official-score and yolo26-kfold when copied on
# 2026-12-11). Our own team's code, copied unmodified below this header, including its pylint
# comment. It is the team's reading of CDC Document 04; the organizers publish no scorer.
# Used by tests/test_doc04_parity.py and trackan.score.crosscheck.
"""Document 04 scorer: detection mean F1 over IoU 0.50 to 0.85 and pooled sequence IDF1 at 0.5."""

import numpy as np
from scipy.optimize import linear_sum_assignment

THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
TRACK_IOU = 0.5

PerFrame = list[list[tuple[int, np.ndarray]]]  # per frame, (track id, x, y, w, h) pairs


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (k, 4) and (m, 4) xyxy boxes, shape (k, m)."""
    a, b = a[:, None, :], b[None, :, :]
    wh = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[..., 2] - a[..., 0]).clip(min=0) * (a[..., 3] - a[..., 1]).clip(min=0)
    area_b = (b[..., 2] - b[..., 0]).clip(min=0) * (b[..., 3] - b[..., 1]).clip(min=0)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def f1(tp: float, fp: float, fn: float) -> float:
    """2 TP / (2 TP + FP + FN), 0.0 when all are 0."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def xyxy(xywh: np.ndarray) -> np.ndarray:
    """(N, 4) x, y, w, h boxes as x1, y1, x2, y2."""
    xywh = np.asarray(xywh, dtype=np.float64).reshape(-1, 4)
    return np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1)


def valid_boxes(xywh: np.ndarray, w: float, h: float) -> np.ndarray:
    """Bool per row: finite, positive size, inside [0, w] x [0, h]."""
    b = np.asarray(xywh, dtype=np.float64).reshape(-1, 4)
    finite = np.isfinite(b).all(axis=1)
    x, y, bw, bh = b.T
    with np.errstate(invalid="ignore"):
        return finite & (bw > 0) & (bh > 0) & (x >= 0) & (y >= 0) & (x + bw <= w) & (y + bh <= h)


class F1Counter:
    """Pooled detection counts per IoU threshold, one frame at a time."""

    def __init__(self) -> None:
        self.tp = np.zeros(len(THRESHOLDS))
        self.fp = np.zeros(len(THRESHOLDS))
        self.fn = np.zeros(len(THRESHOLDS))

    def add(self, pred_xyxy: np.ndarray, gt_xyxy: np.ndarray) -> None:
        """Match one frame one-to-one, most matches first, then largest IoU sum."""
        k, m = len(pred_xyxy), len(gt_xyxy)
        pair = iou(pred_xyxy, gt_xyxy) if k and m else np.zeros((k, m))
        for t, thr in enumerate(THRESHOLDS):
            ok = pair >= thr
            tp = 0
            if ok.any():
                rows, cols = linear_sum_assignment(np.where(ok, -(1000.0 + pair), 0.0))
                tp = int(ok[rows, cols].sum())
            self.tp[t] += tp
            self.fp[t] += k - tp
            self.fn[t] += m - tp

    def value(self) -> float:
        """Mean over thresholds of the pooled F1."""
        return float(np.mean([f1(*c) for c in zip(self.tp, self.fp, self.fn, strict=True)]))


class DetectionScore:
    """Pooled detection counts over frames, mean F1 over thresholds."""

    def __init__(self) -> None:
        self.counter = F1Counter()
        self.seen = False

    def add(self, pred_xywh: np.ndarray, gt_xywh: np.ndarray, w: float, h: float) -> None:
        """Count one frame, invalid predictions are FP at every threshold."""
        pred = np.asarray(pred_xywh, dtype=np.float64).reshape(-1, 4)
        gt = np.asarray(gt_xywh, dtype=np.float64).reshape(-1, 4)
        ok = valid_boxes(pred, w, h)
        self.counter.add(xyxy(pred[ok]), xyxy(gt))
        self.counter.fp += int((~ok).sum())
        self.seen = self.seen or len(pred) > 0 or len(gt) > 0

    def value(self) -> float:
        """Mean over thresholds of the pooled F1, 0.0 when nothing was seen."""
        return self.counter.value() if self.seen else 0.0


def sequence_counts(pred: PerFrame, gt: PerFrame, w: float, h: float) -> tuple[int, int, int]:
    """Return (idtp, idfp, idfn) for one sequence of per-frame (track_id, xywh) lists."""
    # pylint: disable=too-many-locals
    if len(pred) != len(gt):
        raise ValueError("pred and gt frame lists differ in length")
    hits: dict[tuple[int, int], int] = {}
    n_pred = n_gt = 0
    for pf, gf in zip(pred, gt, strict=True):
        n_pred += len(pf)
        n_gt += len(gf)
        if not pf or not gf:
            continue
        boxes = stack(pf)
        ok = valid_boxes(boxes, w, h)
        if not ok.any():
            continue
        hit = iou(xyxy(boxes[ok]), xyxy(stack(gf))) >= TRACK_IOU
        pids = [pf[i][0] for i in np.flatnonzero(ok)]
        credited = set()
        for r, pid in enumerate(pids):
            for c in np.flatnonzero(hit[r]):
                credited.add((pid, gf[c][0]))
        for key in credited:
            hits[key] = hits.get(key, 0) + 1
    idtp = 0
    if hits:
        pid_ix = {p: i for i, p in enumerate(sorted({p for p, _ in hits}))}
        gid_ix = {g: i for i, g in enumerate(sorted({g for _, g in hits}))}
        mat = np.zeros((len(pid_ix), len(gid_ix)))
        for (p, g), n in hits.items():
            mat[pid_ix[p], gid_ix[g]] = n
        rows, cols = linear_sum_assignment(mat, maximize=True)
        idtp = int(mat[rows, cols].sum())
    return idtp, n_pred - idtp, n_gt - idtp


class IDF1Score:
    """Pooled identity counts over sequences."""

    def __init__(self) -> None:
        self.idtp = self.idfp = self.idfn = 0

    def add(self, pred: PerFrame, gt: PerFrame, w: float, h: float) -> None:
        """Score one sequence and pool its counts."""
        self.add_counts(*sequence_counts(pred, gt, w, h))

    def add_counts(self, idtp: int, idfp: int, idfn: int) -> None:
        """Pool counts of one sequence."""
        self.idtp += idtp
        self.idfp += idfp
        self.idfn += idfn

    def value(self) -> float:
        """Pooled 2 IDTP / (2 IDTP + IDFP + IDFN)."""
        return f1(self.idtp, self.idfp, self.idfn)


def stack(pairs: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """(N, 4) boxes of (track id, box) pairs."""
    return np.array([np.asarray(b, dtype=np.float64).reshape(4) for _, b in pairs]).reshape(-1, 4)


def score_sequence(
    pred: PerFrame, gt: PerFrame, size: tuple[float, float], det: DetectionScore, idf1: IDF1Score
) -> None:
    """Add one sequence of a width x height video to the detection and identity counts."""
    w, h = size
    for p, g in zip(pred, gt, strict=True):
        det.add(stack(p), stack(g), w, h)
    idf1.add(pred, gt, w, h)
