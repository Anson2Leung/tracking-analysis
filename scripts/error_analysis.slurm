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
#   sbatch scripts/error_analysis.slurm
# Finished oracle results are kept, so a stopped job can be submitted again.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
BASE="$SCRATCH/runs/baseline-v1"
FT23="$SCRATCH/fishtrack23_clean/data/shard_4"
COMP="$SCRATCH/Competition_Dataset"
DETS="$SCRATCH/runs/ft23-validate-e10"
OUT="$SCRATCH/runs/errors/botsort-ft23-tune"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v1/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for dir in "$BASE" "$DETS" "$FT23" "$COMP"; do
  [[ -d "$dir" ]] || { echo "ERROR: missing folder $dir" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"

oracle() {  # <split name> <release root>
  "$PYTHON_BIN" -m trackan.score.baseline oracle --name "$1" --release-root "$2" --base "$BASE"
}
echo "=== oracle results for every frozen split"
oracle ft23-validate "$FT23"
oracle comp-extra "$COMP"
oracle comp-validate "$COMP"
"$PYTHON_BIN" -m trackan.score.baseline table --base "$BASE" --out "$BASE/BASELINE.md"

echo "=== error analysis"
"$PYTHON_BIN" -m trackan.score.errors --base "$BASE" --name ft23-validate \
  --release-root "$FT23" --dets-run "$DETS" --out "$OUT"
echo "Done. Report: $OUT/errors.md. Baseline table with oracle rows: $BASE/BASELINE.md"
