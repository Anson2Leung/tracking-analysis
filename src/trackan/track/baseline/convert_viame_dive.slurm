#!/bin/bash
#SBATCH --job-name=fishtrack23-convert
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=fishtrack23-convert-%j.out
#SBATCH --error=fishtrack23-convert-%j.err

set -Eeuo pipefail

# Submit conversion with an optional dependency on an earlier job:
#   bash convert_viame_dive.slurm --submit /path/to/FishTrack23 /path/to/output [earlier-job-id]
# Replace earlier-job-id with the numeric ID printed by sbatch; it is not filled in automatically.
# Direct submission without a dependency is also supported:
#   sbatch convert_viame_dive.slurm /path/to/FishTrack23 /path/to/output

if [[ "${1:-}" == "--submit" ]]; then
  if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash $0 --submit /path/to/FishTrack23 /path/to/output [dependency-job-id]" >&2
    exit 2
  fi
  INPUT_ROOT="$2"
  DATA_OUT="$3"
  SCRIPT_PATH="$(cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0")"
  SUBMIT_ARGS=()
  if [[ $# -eq 4 ]]; then
    DEPENDENCY_JOB_ID="$4"
    if [[ ! "$DEPENDENCY_JOB_ID" =~ ^[0-9]+$ ]]; then
      echo "Dependency job ID must contain digits only: $DEPENDENCY_JOB_ID" >&2
      exit 2
    fi
    SUBMIT_ARGS+=(--dependency="afterany:$DEPENDENCY_JOB_ID")
  fi
  exec sbatch "${SUBMIT_ARGS[@]}" "$SCRIPT_PATH" "$INPUT_ROOT" "$DATA_OUT"
fi

if [[ $# -ne 2 ]]; then
  echo "Usage: sbatch $0 /path/to/FishTrack23 /path/to/output" >&2
  exit 2
fi

INPUT_ROOT="$(cd -- "$1" && pwd)"
DATA_OUT="$2"
# SLURM runs a staged copy of this script from its spool directory, so resolve
# the repository from the directory where sbatch was invoked instead.
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
CONVERTER="$PROJECT_ROOT/src/trackan/track/baseline/convert_viame_dive.py"
UV_BIN="${UV_BIN:-uv}"

if [[ ! -d "$INPUT_ROOT/Train" && ! -d "$INPUT_ROOT/train" ]]; then
  echo "Input root must contain Train/ (or train/): $INPUT_ROOT" >&2
  exit 1
fi
if [[ ! -d "$INPUT_ROOT/Test" && ! -d "$INPUT_ROOT/test" ]]; then
  echo "Input root must contain Test/ (or test/): $INPUT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$CONVERTER" ]]; then
  echo "Converter not found: $CONVERTER" >&2
  exit 1
fi
if ! command -v "$UV_BIN" >/dev/null 2>&1; then
  echo "uv not found. Load/install uv or set UV_BIN to its executable path." >&2
  exit 1
fi

echo "Converting FishTrack23 from: $INPUT_ROOT"
echo "COCO dataset destination: $DATA_OUT"
"$UV_BIN" run --no-project --with opencv-python-headless \
  python "$CONVERTER" "$INPUT_ROOT" --out "$DATA_OUT"
