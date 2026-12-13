#!/bin/bash
#SBATCH --job-name=reid-crops
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=reid-crops-%j.out
#SBATCH --error=reid-crops-%j.err

# Cuts the re-ID training crops from the FishTrack23 train splits (trackan.track.reid.crops).
# No GPU. From the repository root:
#   sbatch scripts/reid_prepare.slurm
# The output folder must not exist yet; delete it to start over.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN, DATA (folder of shard_1..4), OUT.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
DATA="${DATA:-$SCRATCH/fishtrack23_clean/data}"
OUT="${OUT:-$SCRATCH/reid_crops}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d src/trackan ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
[[ -f "$DATA/shard_4/manifest.json" ]] || { echo "ERROR: no $DATA/shard_4/manifest.json" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"
"$PYTHON_BIN" -m trackan.track.reid.crops --data-root "$DATA" --exclude-root "$DATA/shard_4" \
  --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "Done. Counts: $OUT/summary.json"
