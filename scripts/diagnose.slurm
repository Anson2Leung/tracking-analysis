#!/bin/bash
#SBATCH --job-name=diagnose
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=diagnose-%j.out
#SBATCH --error=diagnose-%j.err

# Why do the detectors miss fish? Recall of the baseline's saved detections by confidence floor,
# IoU, fish size and label type (hand-labeled or interpolated), plus the boxes that match no fish.
# No GPU. From the repository root:
#   sbatch scripts/diagnose.slurm                    # baseline v1: FishTrack23 tune half + comp-extra
# For a baseline v2 (FishTrack23 only):
#   B=$SCRATCH/runs/baseline-v2-seed0_heldout
#   BASE=$B SPLITS=ft23-validate DETS_ft23_validate=$SCRATCH/runs/ft23-validate-x sbatch scripts/diagnose.slurm
# comp-validate is a report split and is refused. Crops of the images (the gallery) are made for
# FishTrack23 only; look at them on Koa. The competition reports hold counts only.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN, BASE, SPLITS, GALLERY (crops per kind for
# FishTrack23, default 40; 0 for none), OUT, DETS_<split> (the split name with _ for -, default
# $SCRATCH/runs/<split>-e10).

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
BASE="${BASE:-$SCRATCH/runs/baseline-v1}"
SPLITS="${SPLITS:-ft23-validate comp-extra}"
GALLERY="${GALLERY:-40}"
OUT="${OUT:-$SCRATCH/runs/diagnose/$(basename "$BASE")}"
declare -A ROOT=(
  [ft23-validate]="$SCRATCH/fishtrack23_clean/data/shard_4"
  [comp-validate]="$SCRATCH/Competition_Dataset"
  [comp-extra]="$SCRATCH/Competition_Dataset"
)

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v1/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
[[ -d "$BASE" ]] || { echo "ERROR: missing folder $BASE" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"

for split in $SPLITS; do
  [[ -f "$BASE/$split/manifest.json" ]] || { echo "skipping $split: not frozen in $BASE"; continue; }
  var="DETS_${split//-/_}"
  dets="${!var:-$SCRATCH/runs/$split-e10}"
  [[ -d "$dets" && -d "${ROOT[$split]}" ]] || { echo "ERROR: missing $dets or ${ROOT[$split]}" >&2; exit 1; }
  gallery=0
  [[ "$split" == ft23-* ]] && gallery="$GALLERY"
  echo "=== $split (detections $dets)"
  "$PYTHON_BIN" -m trackan.score.diagnose --base "$BASE" --name "$split" \
    --release-root "${ROOT[$split]}" --dets-run "$dets" --gallery "$gallery" --out "$OUT/$split"
done
echo "Done. Reports: $OUT/<split>/diagnose.md (crops: $OUT/ft23-validate/gallery)"
