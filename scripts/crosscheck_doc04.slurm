#!/bin/bash
#SBATCH --job-name=crosscheck
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=crosscheck-%j.out
#SBATCH --error=crosscheck-%j.err

# Runs our detection and tracking scorers and the team's Document 04 scorer (copied from
# CDC-Challenge-2026) on the saved detections and tracks of a frozen baseline, and reports any
# difference per chunk. No GPU. From the repository root:
#   sbatch scripts/crosscheck_doc04.slurm                     # baseline v1: all three splits
# For a baseline v2 made by scripts/detect_x.slurm (FishTrack23 only):
#   B=$SCRATCH/runs/baseline-v2-seed0_heldout
#   BASE=$B SPLITS=ft23-validate DETS_ft23_validate=$SCRATCH/runs/ft23-validate-x sbatch scripts/crosscheck_doc04.slurm
# The reports hold counts only. The competition splits use official boxes, so keep their reports
# on Koa and share only the aggregate tables.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN, BASE, SPLITS, TRACKERS (labels, default
# all), CONF (detection cut-off, default 0.5), OUT, and DETS_<split> (the split name with _ for -,
# for example DETS_ft23_validate): the folder with <detector>/dets of that split, default
# $SCRATCH/runs/<split>-e10.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
BASE="${BASE:-$SCRATCH/runs/baseline-v1}"
SPLITS="${SPLITS:-ft23-validate comp-validate comp-extra}"
CONF="${CONF:-0.5}"
OUT="${OUT:-$SCRATCH/runs/crosscheck/$(basename "$BASE")}"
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
  echo "=== $split (detections $dets)"
  # shellcheck disable=SC2086  # TRACKERS is a list of labels
  "$PYTHON_BIN" -m trackan.score.crosscheck --base "$BASE" --name "$split" \
    --release-root "${ROOT[$split]}" --dets-run "$dets" --conf "$CONF" \
    ${TRACKERS:+--trackers $TRACKERS} --out "$OUT/$split"
done
echo "Done. Reports: $OUT/<split>/crosscheck.md"
