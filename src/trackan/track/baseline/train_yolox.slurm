#!/bin/bash
#SBATCH --job-name=train-yolox-fish23
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=train-yolox-fish23-%j.out
#SBATCH --error=train-yolox-fish23-%j.err

set -Eeuo pipefail

# Submit with an optional dependency on a prior job (such as conversion):
#   bash train_yolox.slurm --submit /path/to/fishtrack23_coco [conversion-job-id]
# Replace conversion-job-id with the numeric ID printed by sbatch; it is not filled in automatically.
# Direct submission without a dependency is also supported:
#   sbatch train_yolox.slurm /path/to/fishtrack23_coco

if [[ "${1:-}" == "--submit" ]]; then
  if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash $0 --submit /path/to/fishtrack23_coco [dependency-job-id]" >&2
    exit 2
  fi
  DATA_ROOT="$2"
  SCRIPT_PATH="$(cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0")"
  SUBMIT_ARGS=()
  if [[ $# -eq 3 ]]; then
    DEPENDENCY_JOB_ID="$3"
    if [[ ! "$DEPENDENCY_JOB_ID" =~ ^[0-9]+$ ]]; then
      echo "Dependency job ID must contain digits only: $DEPENDENCY_JOB_ID" >&2
      exit 2
    fi
    SUBMIT_ARGS+=(--dependency="afterok:$DEPENDENCY_JOB_ID")
  fi
  exec sbatch "${SUBMIT_ARGS[@]}" "$SCRIPT_PATH" "$DATA_ROOT"
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: sbatch $0 /path/to/fishtrack23_coco" >&2
  exit 2
fi

if [[ ! -d "$1" ]]; then
  echo "Dataset directory not found: $1" >&2
  exit 1
fi
# Absolute path: the job changes into the YOLOX checkout before training starts.
DATA_ROOT="$(cd -- "$1" && pwd)"

readonly YOLOX_REPO="/home/ansonl32/YOLOX"
readonly EXP_FILE="/home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py"
readonly CHECKPOINT="/home/ansonl32/koa_scratch/YOLOX/yolox_s.pth"
readonly TRAINING_OUT="/home/ansonl32/koa_scratch/YOLOX_outputs"

PYTHON_BIN="${PYTHON_BIN:-python3}"
BATCH_SIZE="${BATCH_SIZE:-8}"
# Optional: continue an interrupted run from its last saved epoch, for example
#   sbatch --export=ALL,RESUME_CKPT=$TRAINING_OUT/yolox_s-fishtrack23/latest_ckpt.pth ...
RESUME_CKPT="${RESUME_CKPT:-}"

for required_path in "$YOLOX_REPO/tools/train.py" "$EXP_FILE" \
  "$DATA_ROOT/annotations/instances_train2017.json" \
  "$DATA_ROOT/annotations/instances_val2017.json" \
  "$DATA_ROOT/train2017" "$DATA_ROOT/val2017"; do
  if [[ ! -e "$required_path" ]]; then
    echo "Required file or directory not found: $required_path" >&2
    echo "Build the dataset first: src/trackan/track/baseline/convert_viame_dive.slurm (raw VIAME data)" >&2
    echo "or trackan.track.baseline.prepare_drive_release (Google Drive shards); see src/trackan/track/baseline/README.md." >&2
    exit 1
  fi
done
if [[ -n "$RESUME_CKPT" ]]; then
  START_CKPT="$RESUME_CKPT"
  CKPT_ARGS=(--resume -c "$RESUME_CKPT")
else
  START_CKPT="$CHECKPOINT"
  CKPT_ARGS=(-c "$CHECKPOINT")
fi
if [[ ! -f "$START_CKPT" ]]; then
  echo "Checkpoint not found: $START_CKPT" >&2
  exit 1
fi

export PYTHONPATH="$YOLOX_REPO${PYTHONPATH:+:$PYTHONPATH}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to the environment containing PyTorch and YOLOX." >&2
  exit 1
fi

# The environment's bin directory must be on PATH: PyTorch finds ninja by name, and the
# interpreter is run by path (not activated), so a venv-installed ninja is not found otherwise.
PYTHON_DIR="$(cd -- "$(dirname -- "$(command -v "$PYTHON_BIN")")" && pwd)"
export PATH="$PYTHON_DIR:$PATH"

# YOLOX compiles a small C++ extension (fast COCO eval) the first time it evaluates, which
# happens at the end of the first epoch. It needs ninja and a C++ compiler; check now
# rather than after hours of training.
if ! command -v ninja >/dev/null 2>&1; then
  echo "ninja not found on PATH. Install it in the training environment (uv sync --extra detect)." >&2
  exit 1
fi
CXX_BIN="${CXX:-c++}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then
  echo "No C++ compiler found ($CXX_BIN or g++). Load a compiler module (for example a gcc" >&2
  echo "module on Koa) or set CXX, because YOLOX compiles its COCO evaluation op at runtime." >&2
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import importlib
import sys

# Everything tools/train.py needs at import time, so a missing package fails here in
# seconds instead of after the job has waited in the GPU queue. All problems are listed.
required = [
    "torch", "cv2", "loguru", "tabulate", "pycocotools", "thop", "torch.utils.tensorboard",
    "yolox", "yolox.core", "yolox.exp", "yolox.utils",
]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # ImportError, or a package failing while it imports
        missing.append(f"  {name}: {type(exc).__name__}: {exc}")
if missing:
    raise SystemExit(
        "Training environment is incomplete; set PYTHON_BIN to an environment with PyTorch,\n"
        "YOLOX's dependencies and the YOLOX checkout importable "
        "(uv sync --extra detect):\n" + "\n".join(missing)
    )

import torch
import yolox

print(f"Python: {sys.executable}")
print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
print(f"YOLOX: {yolox.__file__}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access the allocated GPU; check the cluster environment.")
PY

cd "$YOLOX_REPO"
echo "Starting YOLOX-S training with one GPU and batch size $BATCH_SIZE"
echo "Using converted COCO dataset: $DATA_ROOT"
echo "Starting from checkpoint: $START_CKPT${RESUME_CKPT:+ (resuming)}"
"$PYTHON_BIN" tools/train.py \
  -f "$EXP_FILE" \
  -d 1 \
  -b "$BATCH_SIZE" \
  --fp16 \
  "${CKPT_ARGS[@]}" \
  output_dir "$TRAINING_OUT" \
  data_dir "$DATA_ROOT" \
  num_classes 1
