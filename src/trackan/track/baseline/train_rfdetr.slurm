#!/bin/bash
#SBATCH --job-name=train-rfdetr-fish23
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=train-rfdetr-fish23-%j.out
#SBATCH --error=train-rfdetr-fish23-%j.err

set -Eeuo pipefail

# Train RF-DETR on FishTrack23, the counterpart of train_yolox.slurm.
#
#   sbatch train_rfdetr.slurm /path/to/fishtrack23_rfdetr
#   bash   train_rfdetr.slurm --submit /path/to/fishtrack23_rfdetr [dependency-job-id]
#
# The dataset is the tree written by prepare_rfdetr_dataset (train/, valid/), which is made
# from the YOLOX COCO tree:
#   python -m trackan.track.baseline.prepare_rfdetr_dataset /path/to/fishtrack23_coco \
#     --out /path/to/fishtrack23_rfdetr
#
# Settings (environment variables, all optional; pass with sbatch --export=ALL,NAME=value):
#   PYTHON_BIN    python of the environment with torch, rfdetr and trackan installed
#   SIZE          nano | small | medium | base (default small, like YOLOX-S)
#   EPOCHS        default 100          BATCH_SIZE  default 8          GRAD_ACCUM  default 2
#   LR            learning rate (default: the model's)
#   OUT_DIR       output directory (default $SCRATCH/RFDETR_outputs/rfdetr_<SIZE>-fishtrack23)
#   RESUME_CKPT   continue an interrupted run from this checkpoint
#   PRETRAIN      starting checkpoint (default: official COCO weights, downloaded on first use)
#   TRAIN_ARGS    extra arguments for trackan.track.baseline.train_rfdetr

if [[ "${1:-}" == "--submit" ]]; then
  if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash $0 --submit /path/to/fishtrack23_rfdetr [dependency-job-id]" >&2
    exit 2
  fi
  DATA_ROOT="$2"
  SCRIPT_PATH="$(cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0")"
  SUBMIT_ARGS=()
  if [[ $# -eq 3 ]]; then
    if [[ ! "$3" =~ ^[0-9]+$ ]]; then
      echo "Dependency job ID must contain digits only: $3" >&2
      exit 2
    fi
    SUBMIT_ARGS+=(--dependency="afterok:$3")
  fi
  exec sbatch "${SUBMIT_ARGS[@]}" "$SCRIPT_PATH" "$DATA_ROOT"
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: sbatch $0 /path/to/fishtrack23_rfdetr" >&2
  exit 2
fi
if [[ ! -d "$1" ]]; then
  echo "Dataset directory not found: $1" >&2
  exit 1
fi
DATA_ROOT="$(cd -- "$1" && pwd)"

for required in "$DATA_ROOT/train/_annotations.coco.json" "$DATA_ROOT/valid/_annotations.coco.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Required file not found: $required" >&2
    echo "Build it first: python -m trackan.track.baseline.prepare_rfdetr_dataset (see baseline/README.md)." >&2
    exit 1
  fi
done

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SIZE="${SIZE:-small}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-}"
OUT_DIR="${OUT_DIR:-$SCRATCH/RFDETR_outputs/rfdetr_${SIZE}-fishtrack23}"
RESUME_CKPT="${RESUME_CKPT:-}"
PRETRAIN="${PRETRAIN:-}"
TRAIN_ARGS="${TRAIN_ARGS:-}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to the environment containing PyTorch and rfdetr." >&2
  exit 1
fi
PYTHON_DIR="$(cd -- "$(dirname -- "$(command -v "$PYTHON_BIN")")" && pwd)"
export PATH="$PYTHON_DIR:$PATH"

"$PYTHON_BIN" - <<'PY'
import importlib
import sys

# Everything training needs at import time, so a missing package fails here in seconds
# instead of after the job has waited in the GPU queue. All problems are listed.
required = ["torch", "rfdetr", "trackan.track.baseline.train_rfdetr"]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # ImportError, or a package failing while it imports
        missing.append(f"  {name}: {type(exc).__name__}: {exc}")
if missing:
    raise SystemExit(
        "Training environment is incomplete; set PYTHON_BIN to an environment with PyTorch, "
        "rfdetr and trackan (uv sync --extra detect):\n" + "\n".join(missing)
    )

import torch
import rfdetr

print(f"Python: {sys.executable}")
print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
print(f"rfdetr: {getattr(rfdetr, '__version__', '?')} ({rfdetr.__file__})")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access the allocated GPU; check the cluster environment.")
PY

ARGS=(--output-dir "$OUT_DIR" --size "$SIZE" --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM" --num-workers "${SLURM_CPUS_PER_TASK:-8}")
[[ -n "$LR" ]] && ARGS+=(--lr "$LR")
[[ -n "$PRETRAIN" ]] && ARGS+=(--pretrain-weights "$PRETRAIN")
[[ -n "$RESUME_CKPT" ]] && ARGS+=(--resume "$RESUME_CKPT")
# shellcheck disable=SC2206
[[ -n "$TRAIN_ARGS" ]] && ARGS+=($TRAIN_ARGS)

echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
echo "Started: $(date)   Time limit: ${SLURM_JOB_TIME_LIMIT:-?} (change with sbatch --time=1-00:00:00)"
echo "Starting RF-DETR $SIZE training: batch $BATCH_SIZE x accum $GRAD_ACCUM, $EPOCHS epochs"
echo "Train images: $(grep -o '"file_name"' "$DATA_ROOT/train/_annotations.coco.json" | wc -l)"
echo "Dataset: $DATA_ROOT"
echo "Output:  $OUT_DIR${RESUME_CKPT:+ (resuming from $RESUME_CKPT)}"
"$PYTHON_BIN" -m trackan.track.baseline.train_rfdetr "$DATA_ROOT" "${ARGS[@]}"
