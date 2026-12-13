#!/bin/bash
#SBATCH --job-name=reid-e0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=reid-e0-%j.out
#SBATCH --error=reid-e0-%j.err

# E0: does appearance (re-ID) help BoT-SORT? Compares BoT-SORT with generic re-ID weights against
# the frozen motion-only BoT-SORT: same detections, thresholds and scoring, plus the oracle
# (ground-truth boxes).
#
# Fetch the weights first and set REID_MODEL to their full path (see "Re-ID" in
# src/trackan/track/README.md: on Koa the built-in model name does not work). Then, from the
# repository root:
#   sbatch --export=ALL,REID_MODEL=/full/path/osnet_x0_25_msmt17.pt scripts/reid_e0.slurm
#   NAME=comp-extra sbatch --export=ALL,NAME,REID_MODEL=/full/path/... scripts/reid_e0.slurm
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): NAME (ft23-validate, comp-extra or comp-validate),
# SCRATCH, PYTHON_BIN, CONTROL (1 = also rerun without re-ID, which must differ by zero),
# REID_MODEL (a weights file, a boxmot model name or a hf-hub: MegaDescriptor name; the default is
# OSNet x0.25 trained on MSMT17, a person model). Results go to
# $SCRATCH/runs/compare/botsort-reid-<model>-<NAME>, so models do not overwrite each other.
# MegaDescriptor (CC BY-NC 4.0, Cermak et al., WACV 2024), downloaded on the login node first:
#   sbatch --export=ALL,REID_MODEL=hf-hub:BVRA/MegaDescriptor-L-224 scripts/reid_e0.slurm

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
NAME="${NAME:-ft23-validate}"
CONTROL="${CONTROL:-1}"
REID_MODEL="${REID_MODEL:-osnet-x0-25-msmt17}"
case "$NAME" in
  ft23-validate) ROOT_DIR="$SCRATCH/fishtrack23_clean/data/shard_4"; SPLIT=validate ;;
  comp-extra) ROOT_DIR="$SCRATCH/Competition_Dataset"; SPLIT=extra ;;
  comp-validate) ROOT_DIR="$SCRATCH/Competition_Dataset"; SPLIT=validate ;;
  *) echo "ERROR: unknown NAME $NAME" >&2; exit 1 ;;
esac
BASE="$SCRATCH/runs/baseline-v1"
DETS="$SCRATCH/runs/$NAME-e10"
TAG="$(basename "$REID_MODEL" .pt)"
OUT="$SCRATCH/runs/compare/botsort-reid-$TAG-$NAME"
# compute nodes may have no internet: use the Hugging Face cache filled on the login node
if [[ "$REID_MODEL" == hf-hub:* ]]; then
  export HF_HOME="${HF_HOME:-$SCRATCH/hf}" HF_HUB_OFFLINE=1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v1/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for dir in "$BASE/$NAME" "$DETS" "$ROOT_DIR"; do
  [[ -d "$dir" ]] || { echo "ERROR: missing folder $dir" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD), $NAME, $TAG"
"$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"

# BoT-SORT's settings in baselines/v1/config.json
ARGS=(--tracker-param track_high_thresh=0.3 --tracker-param track_low_thresh=0.1
  --tracker-param new_track_thresh=0.3)
REID=(--tracker-param use_embeddings=true --tracker-param reid_device=cuda:0
  --tracker-param "reid_model=$REID_MODEL")

# compare needs the oracle baseline; finished results are kept
"$PYTHON_BIN" -m trackan.score.baseline oracle --name "$NAME" --release-root "$ROOT_DIR" \
  --base "$BASE"

echo "=== two-chunk check"
"$PYTHON_BIN" -m trackan.track.run_tracker --release-root "$ROOT_DIR" --split "$SPLIT" \
  --detections "$DETS/rfdetr/dets" --tracker boxmot:botsort "${ARGS[@]}" "${REID[@]}" \
  --max-sequences 2 --out "$OUT/smoke" --overwrite

compare() {  # <out dir> <extra tracker arguments...>
  local out="$1"
  shift
  "$PYTHON_BIN" -m trackan.score.compare --base "$BASE" --name "$NAME" \
    --release-root "$ROOT_DIR" --dets-run "$DETS" --no-score-filter \
    --tracker boxmot:botsort "${ARGS[@]}" "$@" --out "$out"
}

if [[ "$CONTROL" == 1 ]]; then
  echo "=== control without re-ID: the boxmot_botsort row must be zero"
  compare "$OUT/control"
fi
echo "=== with re-ID"
compare "$OUT/reid" "${REID[@]}"
echo "Done. Reports: $OUT/reid/comparison.md and $OUT/control/comparison.md"
