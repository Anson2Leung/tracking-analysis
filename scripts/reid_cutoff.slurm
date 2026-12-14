#!/bin/bash
#SBATCH --job-name=reid-cutoff
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=reid-cutoff-%j.out
#SBATCH --error=reid-cutoff-%j.err

# Is BoT-SORT's appearance cutoff (appearance_thresh, default 0.62) why re-ID makes it worse? Runs
# BoT-SORT with re-ID at one cutoff against the frozen motion-only BoT-SORT on FishTrack23: same
# detections, thresholds and scoring, plus the oracle (ground-truth boxes). Reports one half only,
# so `holdout` stays unread while the cutoff is chosen. From the repository root:
#   for c in 0.4 0.25 0.1; do sbatch --export=ALL,CUTOFF=$c scripts/reid_cutoff.slurm; done
# Pick the cutoff with the highest tune IDF1, averaged over the two detectors. Only if it beats
# motion-only BoT-SORT there, run it once on the other half:
#   sbatch --export=ALL,CUTOFF=<value>,HALF=holdout scripts/reid_cutoff.slurm
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): CUTOFF (required), HALF (tune or holdout), SCRATCH, PYTHON_BIN,
# REID_MODEL (default MegaDescriptor-T, CC BY-NC 4.0, Cermak et al., WACV 2024, downloaded on the
# login node first; a weights file or boxmot model name also works).

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
CUTOFF="${CUTOFF:?set CUTOFF, e.g. sbatch --export=ALL,CUTOFF=0.25 scripts/reid_cutoff.slurm}"
HALF="${HALF:-tune}"
REID_MODEL="${REID_MODEL:-hf-hub:BVRA/MegaDescriptor-T-224}"
NAME=ft23-validate
ROOT_DIR="$SCRATCH/fishtrack23_clean/data/shard_4"
SPLIT=validate
BASE="$SCRATCH/runs/baseline-v1"
DETS="$SCRATCH/runs/$NAME-e10"
TAG="$(basename "$REID_MODEL" .pt)"
OUT="$SCRATCH/runs/compare/botsort-reid-cutoff$CUTOFF-$TAG-$HALF"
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

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD), $NAME, $TAG, cutoff $CUTOFF, $HALF"
"$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"

# BoT-SORT's settings in baselines/v1/config.json
ARGS=(--tracker-param track_high_thresh=0.3 --tracker-param track_low_thresh=0.1
  --tracker-param new_track_thresh=0.3)
REID=(--tracker-param use_embeddings=true --tracker-param reid_device=cuda:0
  --tracker-param "reid_model=$REID_MODEL" --tracker-param "appearance_thresh=$CUTOFF")

# compare needs the oracle baseline; finished results are kept
"$PYTHON_BIN" -m trackan.score.baseline oracle --name "$NAME" --release-root "$ROOT_DIR" \
  --base "$BASE"

echo "=== two-chunk check"
"$PYTHON_BIN" -m trackan.track.run_tracker --release-root "$ROOT_DIR" --split "$SPLIT" \
  --detections "$DETS/rfdetr/dets" --tracker boxmot:botsort "${ARGS[@]}" "${REID[@]}" \
  --max-sequences 2 --out "$OUT/smoke" --overwrite

echo "=== re-ID with appearance cutoff $CUTOFF, $HALF half"
"$PYTHON_BIN" -m trackan.score.compare --base "$BASE" --name "$NAME" \
  --release-root "$ROOT_DIR" --dets-run "$DETS" --no-score-filter --half "$HALF" \
  --tracker boxmot:botsort "${ARGS[@]}" "${REID[@]}" --out "$OUT"
echo "Done. Report: $OUT/comparison.md"
