#!/bin/bash
#SBATCH --job-name=smoke-rfdetr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=smoke-rfdetr-%j.out
#SBATCH --error=smoke-rfdetr-%j.err

set -Eeuo pipefail

# Quick end-to-end smoke test of the RF-DETR path, in about an hour or less:
#
#   convert  -> YOLOX COCO tree -> RF-DETR layout, only ~MAX_IMAGES images per split
#   train    -> 1 epoch of RF-DETR on that subset
#   detect   -> write det files for the first MAX_SEQUENCES validate chunks
#   dscore   -> detection score SD (mean F1 over IoU thresholds)
#   track    -> ByteTrack on those det files (iou tracker if BYTETRACK_REPO is unset)
#   tscore   -> HOTA / MOTA / IDF1 for the tracks
#
# The numbers from a 1-epoch model are meaningless; the point is that every stage runs and
# every file format lines up. Submit from the repository root (SLURM runs a staged copy):
#
#   sbatch src/trackan/track/baseline/smoke_rfdetr.slurm [YOLOX_COCO_DIR] [WORK_DIR]
#
# Settings (environment variables, all optional; pass with sbatch --export=ALL,NAME=value):
#   YOLOX_COCO_DIR   YOLOX COCO tree (default: $SCRATCH/fishtrack23_coco), or the first argument
#   WORK_DIR         output directory (default: $SCRATCH/runs/smoke-rfdetr-<job id>)
#   RELEASE_ROOT     release root with manifest.json (default: $SCRATCH/fishtrack23_clean/data/shard_4)
#   SPLIT            release split to evaluate (default: validate)
#   PYTHON_BIN       python with trackan, torch and rfdetr (default: $SCRATCH/fishtrack23-env/bin/python)
#   BYTETRACK_REPO   ByteTrack checkout for the bytetrack tracker (unset: use the iou tracker)
#   MAX_IMAGES       images per split for the training subset (default 400)
#   MAX_SEQUENCES    validate chunks to detect and score (default 3)
#   STAGES           stages to run (default: "convert train detect dscore track tscore")
#   SIZE             RF-DETR size (default small)

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
YOLOX_COCO_DIR="${1:-${YOLOX_COCO_DIR:-$SCRATCH/fishtrack23_coco}}"
WORK_DIR="${2:-${WORK_DIR:-$SCRATCH/runs/smoke-rfdetr-${SLURM_JOB_ID:-local}}}"
RELEASE_ROOT="${RELEASE_ROOT:-$SCRATCH/fishtrack23_clean/data/shard_4}"
SPLIT="${SPLIT:-validate}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
BYTETRACK_REPO="${BYTETRACK_REPO:-}"
MAX_IMAGES="${MAX_IMAGES:-400}"
MAX_SEQUENCES="${MAX_SEQUENCES:-3}"
STAGES="${STAGES:-convert train detect dscore track tscore}"
SIZE="${SIZE:-small}"

# SLURM runs a staged copy of this script, so work from where sbatch was invoked.
[[ -d "${SLURM_SUBMIT_DIR:-}" ]] && cd "$SLURM_SUBMIT_DIR"  # unset or stale (interactive session): stay put

want() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo; echo "=== $* ($(date +%H:%M:%S)) ==="; }
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -x "$PYTHON_BIN" || -n "$(command -v "$PYTHON_BIN" 2>/dev/null)" ]] \
  || die "PYTHON_BIN not found: $PYTHON_BIN"
PYTHON_DIR="$(cd -- "$(dirname -- "$(command -v "$PYTHON_BIN")")" && pwd)"
export PATH="$PYTHON_DIR:$PATH"

DATA="$WORK_DIR/rfdetr_data"
TRAIN="$WORK_DIR/train"
DETS="$WORK_DIR/dets"
TRACKS="$WORK_DIR/tracks"
mkdir -p "$WORK_DIR"
echo "Work directory: $WORK_DIR"
echo "YOLOX COCO tree: $YOLOX_COCO_DIR"
echo "Release: $RELEASE_ROOT ($SPLIT, first $MAX_SEQUENCES sequences)   Stages: $STAGES"

step "check: environment"
"$PYTHON_BIN" - <<'PY'
import sys

import torch

import rfdetr
import trackan.score.detect
import trackan.score.track
import trackan.track.write_detections

print("python:", sys.executable)
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("rfdetr", getattr(rfdetr, "__version__", "?"))
if not torch.cuda.is_available():
    raise SystemExit("no GPU visible to torch; run on a GPU node")
PY
[[ -f "$RELEASE_ROOT/manifest.json" ]] || die "no manifest.json in RELEASE_ROOT: $RELEASE_ROOT"

if want convert; then
  step "convert: YOLOX COCO tree -> RF-DETR layout (subset of $MAX_IMAGES images per split)"
  [[ -d "$YOLOX_COCO_DIR/annotations" ]] || die "not a YOLOX COCO tree: $YOLOX_COCO_DIR"
  rm -rf "$DATA"
  "$PYTHON_BIN" -m trackan.track.baseline.prepare_rfdetr_dataset "$YOLOX_COCO_DIR" \
    --out "$DATA" --max-images "$MAX_IMAGES"
fi

if want train; then
  step "train: RF-DETR $SIZE, 1 epoch"
  [[ -f "$DATA/train/_annotations.coco.json" ]] || die "no dataset in $DATA; run the convert stage"
  "$PYTHON_BIN" -m trackan.track.baseline.train_rfdetr "$DATA" --output-dir "$TRAIN" \
    --size "$SIZE" --epochs 1 --batch-size 4 --grad-accum-steps 1 --num-workers 4
fi

# The checkpoint a finished run leaves behind (best, else the last one).
CKPT=""
for candidate in "$TRAIN/checkpoint_best_total.pth" "$TRAIN/checkpoint_best_regular.pth" \
  "$TRAIN/checkpoint_best_ema.pth" "$TRAIN/last.ckpt"; do
  [[ -f "$candidate" ]] && { CKPT="$candidate"; break; }
done

if want detect; then
  step "detect: RF-DETR det files"
  [[ -n "$CKPT" ]] || die "no checkpoint in $TRAIN (contents: $(ls "$TRAIN" 2>/dev/null | tr '\n' ' '))"
  echo "checkpoint: $CKPT"
  "$PYTHON_BIN" -m trackan.track.write_detections --release-root "$RELEASE_ROOT" \
    --split "$SPLIT" --out "$DETS" --overwrite --max-sequences "$MAX_SEQUENCES" \
    --detector rfdetr --checkpoint "$CKPT" --device cuda:0
fi

if want dscore; then
  step "dscore: detection score (mean F1 over IoU thresholds)"
  "$PYTHON_BIN" -m trackan.score.detect --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --detections "$DETS" --max-sequences "$MAX_SEQUENCES" --conf 0.3 --sweep-conf \
    --json "$WORK_DIR/detection_score.json"
fi

if want track; then
  step "track"
  if [[ -n "$BYTETRACK_REPO" ]]; then
    PYTHONPATH="$BYTETRACK_REPO" "$PYTHON_BIN" -m trackan.track.run_tracker \
      --release-root "$RELEASE_ROOT" --split "$SPLIT" --detections "$DETS" \
      --max-sequences "$MAX_SEQUENCES" --tracker bytetrack --out "$TRACKS" --overwrite
  else
    echo "NOTE: BYTETRACK_REPO is unset; using the iou tracker so this stage still runs."
    "$PYTHON_BIN" -m trackan.track.run_tracker \
      --release-root "$RELEASE_ROOT" --split "$SPLIT" --detections "$DETS" \
      --max-sequences "$MAX_SEQUENCES" --tracker iou --out "$TRACKS" --overwrite
  fi
fi

if want tscore; then
  step "tscore: HOTA / MOTA / IDF1"
  "$PYTHON_BIN" -m trackan.score.track --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --tracks "$TRACKS" --max-sequences "$MAX_SEQUENCES" --json "$WORK_DIR/track_score.json"
fi

echo
echo "Smoke run finished. Results are in $WORK_DIR"
