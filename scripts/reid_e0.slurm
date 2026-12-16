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
# The team's detectors: FishTrack23 (baseline v2, scripts/detect_x.slurm)
#   S=/home/ansonl32/koa_scratch; sbatch --export=ALL,REID_MODEL=...,BASE=$S/runs/baseline-v2-seed0_heldout,\
#   DETS=$S/runs/ft23-validate-x,DETECTORS="rfdetr_l_base rfdetr_l_comp yolo26x_seed0_heldout" \
#     scripts/reid_e0.slurm
# and the team's two held-out competition chunks (baseline v3, scripts/reproduce_team.slurm):
#   sbatch --export=ALL,NAME=comp-heldout,REID_MODEL=... scripts/reid_e0.slurm
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): NAME (ft23-validate, comp-extra, comp-validate or comp-heldout),
# BASE (frozen baseline), DETS (its detections), DETECTORS (space-separated; default all),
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
  comp-heldout) ROOT_DIR="$SCRATCH/Competition_Dataset"; SPLIT=validate ;;
  *) echo "ERROR: unknown NAME $NAME" >&2; exit 1 ;;
esac
if [[ "$NAME" == comp-heldout ]]; then
  DEFAULT_BASE="$SCRATCH/runs/baseline-v3" DEFAULT_DETS="$SCRATCH/runs/comp-heldout-team"
else
  DEFAULT_BASE="$SCRATCH/runs/baseline-v1" DEFAULT_DETS="$SCRATCH/runs/$NAME-e10"
fi
BASE="${BASE:-$DEFAULT_BASE}"
DETS="${DETS:-$DEFAULT_DETS}"
DETECTORS="${DETECTORS:-}"
TAG="$(basename "$REID_MODEL" .pt)"
OUT="$SCRATCH/runs/compare/botsort-reid-$TAG-$NAME"
# another baseline gets its own folder, so v1 results are not overwritten
[[ "$(basename "$BASE")" == baseline-v1 ]] || OUT+="-$(basename "$BASE")"
# compute nodes may have no internet: use the Hugging Face cache filled on the login node
if [[ "$REID_MODEL" == hf-hub:* ]]; then
  export HF_HOME="${HF_HOME:-$SCRATCH/hf}" HF_HUB_OFFLINE=1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v1/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for dir in "$BASE/$NAME" "$DETS" "$ROOT_DIR"; do
  [[ -d "$dir" ]] || { echo "ERROR: missing folder $dir" >&2; exit 1; }
done
# the config the baseline was frozen with: v2 keeps its own copy, v1 and v3 are in the repository
CONFIG="$BASE/config.json"
if [[ ! -f "$CONFIG" ]]; then
  CONFIG=baselines/v1/config.json
  [[ "$NAME" != comp-heldout ]] || CONFIG=baselines/v3/config.json
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD), $NAME, $TAG"
"$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"

# BoT-SORT's settings, from the baseline's config (the thresholds differ between baselines)
BOTSORT="$("$PYTHON_BIN" -c 'import json, sys
print(*json.load(open(sys.argv[1]))["trackers"]["boxmot_botsort"]["args"])' "$CONFIG")"
read -r -a ARGS <<< "${BOTSORT//$'\r'/}"
read -r -a CHOSEN <<< "$DETECTORS"
SMOKE="${CHOSEN[0]:-$("$PYTHON_BIN" -c 'import json, sys
print(json.load(open(sys.argv[1]))["detectors"][0])' "$CONFIG" | tr -d '\r')}"
echo "config $CONFIG, BoT-SORT ${ARGS[*]}, detectors ${DETECTORS:-all}"
REID=(--tracker-param use_embeddings=true --tracker-param reid_device=cuda:0
  --tracker-param "reid_model=$REID_MODEL")

# compare needs the oracle baseline; finished results are kept
"$PYTHON_BIN" -m trackan.score.baseline oracle --name "$NAME" --release-root "$ROOT_DIR" \
  --base "$BASE"

echo "=== two-chunk check"
SMOKE_CHUNKS=(--max-sequences 2)
# the team chunks have detections for these two only
[[ "$NAME" != comp-heldout ]] || SMOKE_CHUNKS=(--chunks 0306 0507)
"$PYTHON_BIN" -m trackan.track.run_tracker --release-root "$ROOT_DIR" --split "$SPLIT" \
  --detections "$DETS/$SMOKE/dets" --tracker boxmot:botsort "${ARGS[@]}" "${REID[@]}" \
  "${SMOKE_CHUNKS[@]}" --out "$OUT/smoke" --overwrite

compare() {  # <out dir> <extra tracker arguments...>
  local out="$1"
  shift
  "$PYTHON_BIN" -m trackan.score.compare --base "$BASE" --name "$NAME" \
    --release-root "$ROOT_DIR" --dets-run "$DETS" --no-score-filter \
    --config "$CONFIG" ${DETECTORS:+--detectors "${CHOSEN[@]}"} \
    --tracker boxmot:botsort "${ARGS[@]}" "$@" --out "$out"
}

if [[ "$CONTROL" == 1 ]]; then
  echo "=== control without re-ID: the boxmot_botsort row must be zero"
  compare "$OUT/control"
fi
echo "=== with re-ID"
compare "$OUT/reid" "${REID[@]}"
echo "Done. Reports: $OUT/reid/comparison.md and $OUT/control/comparison.md"
