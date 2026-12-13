#!/bin/bash
#SBATCH --job-name=reid-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=reid-train-%j.out
#SBATCH --error=reid-train-%j.err

# Fine-tunes OSNet x0.25 and MegaDescriptor-T-224 on the crops of scripts/reid_prepare.slurm.
# Compute nodes may have no internet, so download MegaDescriptor first, on the login node
# (see "Re-ID" in src/trackan/track/README.md). Then, from the repository root:
#   sbatch scripts/reid_train.slurm
#   sbatch --export=ALL,MODELS=osnet scripts/reid_train.slurm     # one of the two
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# MegaDescriptor is CC BY-NC 4.0 (Cermak et al., WACV 2024); the fine-tuned weights keep that
# license: do not commit or redistribute them.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN, CROPS, MODELS, EPOCHS.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
CROPS="${CROPS:-$SCRATCH/reid_crops}"
MODELS="${MODELS:-osnet megadescriptor-t}"
EPOCHS="${EPOCHS:-10}"
WEIGHTS="$SCRATCH/reid_models"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d src/trackan ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
[[ -f "$CROPS/index.csv" ]] || { echo "ERROR: no crops; run scripts/reid_prepare.slurm" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}" HF_HUB_OFFLINE=1

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"
"$PYTHON_BIN" -c "import timm, torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"

for model in $MODELS; do
  echo "=== $model"
  args=(--crops "$CROPS" --model "$model" --epochs "$EPOCHS"
    --workers "${SLURM_CPUS_PER_TASK:-8}")
  case "$model" in
    osnet) args+=(--weights "$WEIGHTS/osnet_x0_25_msmt17.pt" --out "$WEIGHTS/osnet_x0_25_fish.pt") ;;
    megadescriptor-t) args+=(--out "$WEIGHTS/megadescriptor_t_fish.pt") ;;
    *) echo "ERROR: unknown model $model" >&2; exit 1 ;;
  esac
  "$PYTHON_BIN" -m trackan.track.reid.train "${args[@]}"
done
echo "Done. Weights and scores: $WEIGHTS"
