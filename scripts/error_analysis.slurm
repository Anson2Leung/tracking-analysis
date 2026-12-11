#!/bin/bash
#SBATCH --job-name=errors
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=errors-%j.out
#SBATCH --error=errors-%j.err

# Adds the oracle (ground-truth boxes) results to the frozen baseline, then counts where BoT-SORT
# loses identities on the FishTrack23 tune half. No GPU. From the repository root:
#   sbatch scripts/error_analysis.slurm                     # baseline v1
# For a baseline v2 made by scripts/detect_x.slurm (here the seed0/heldout selection):
#   B=$SCRATCH/runs/baseline-v2-seed0_heldout
#   BASE=$B CONFIG=$B/config.json DETS=$SCRATCH/runs/ft23-validate-x sbatch scripts/error_analysis.slurm
# Finished oracle results are kept, so a stopped job can be submitted again.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN, BASE, CONFIG, DETS, OUT.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
V1="$SCRATCH/runs/baseline-v1"
BASE="${BASE:-$V1}"
CONFIG="${CONFIG:-baselines/v1/config.json}"
FT23="$SCRATCH/fishtrack23_clean/data/shard_4"
COMP="$SCRATCH/Competition_Dataset"
DETS="${DETS:-$SCRATCH/runs/ft23-validate-e10}"
suffix=""
[[ "$BASE" == "$V1" ]] || suffix="-$(basename "$BASE")"
OUT="${OUT:-$SCRATCH/runs/errors/botsort-ft23-tune$suffix}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v1/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "ERROR: missing $CONFIG" >&2; exit 1; }
for dir in "$BASE" "$DETS" "$FT23"; do
  [[ -d "$dir" ]] || { echo "ERROR: missing folder $dir" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"

oracle() {  # <split name> <release root>
  "$PYTHON_BIN" -m trackan.score.baseline oracle --name "$1" --release-root "$2" --base "$BASE"
}
echo "=== oracle results for every frozen split"
oracle ft23-validate "$FT23"
for split in comp-extra comp-validate; do  # baseline v2 has no competition splits
  [[ ! -f "$BASE/$split/manifest.json" ]] || oracle "$split" "$COMP"
done
"$PYTHON_BIN" -m trackan.score.baseline table --config "$CONFIG" --base "$BASE" \
  --out "$BASE/BASELINE.md"

echo "=== error analysis"
"$PYTHON_BIN" -m trackan.score.errors --config "$CONFIG" --base "$BASE" --name ft23-validate \
  --release-root "$FT23" --dets-run "$DETS" --out "$OUT"
echo "Done. Report: $OUT/errors.md. Baseline table with oracle rows: $BASE/BASELINE.md"
