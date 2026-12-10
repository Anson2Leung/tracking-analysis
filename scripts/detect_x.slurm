#!/bin/bash
#SBATCH --job-name=detect-x
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=detect-x-%j.out
#SBATCH --error=detect-x-%j.err

# Detections on FishTrack23 validate from YOLO26-X and the two RF-DETR-L checkpoints, then a
# frozen baseline v2 (which includes the oracle). Run scripts/setup_detx_env.sh once first.
# From the repository root, naming the YOLO26-X weights as seed<0-2>/<heldout|fold0|fold1|fold2>:
#   sbatch scripts/detect_x.slurm                                  # seed0/heldout
#   sbatch scripts/detect_x.slurm seed2/heldout                    # another model
#   sbatch scripts/detect_x.slurm seed0/heldout seed1/heldout      # compare several
# Each selection gets its own baseline folder, runs/baseline-v2-<selection>.
# Finished detections and scores are kept, so a stopped job can be submitted again.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# FishTrack23 only: YOLO26-X trained on competition data that our competition splits contain.
# The folder names under SCRATCH do not match the models (YOLO26_L holds YOLO26-X and
# RFDETR_X holds RF-DETR-L).
#
# Settings (environment variables): SCRATCH, PYTHON_BIN (tracking and scoring), PYTHON_X
# (detection), YOLO26_DIR, RFDETR_BASE, RFDETR_COMP, TILE (RF-DETR tile size; 0 = whole frame),
# RUN (detections), BASE. Changing a checkpoint or TILE needs a new RUN and BASE.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
PYTHON_X="${PYTHON_X:-$SCRATCH/detx-env/bin/python}"
YOLO26_DIR="${YOLO26_DIR:-$SCRATCH/YOLO26_L}"
RFDETR_BASE="${RFDETR_BASE:-$SCRATCH/RFDETR_X/base_last.ckpt}"
RFDETR_COMP="${RFDETR_COMP:-$SCRATCH/RFDETR_X/comp_last.ckpt}"
TILE="${TILE:-704}"  # both RF-DETR-L checkpoints were trained on 704 px tiles
RUN="${RUN:-$SCRATCH/runs/ft23-validate-x}"
OLD="$SCRATCH/runs/ft23-validate-e10"  # the v1 detections
ROOT_DIR="$SCRATCH/fishtrack23_clean/data/shard_4"

# the chosen YOLO26-X weights, sorted so that the same selection names the same baseline
VALID='^seed[0-2]/(heldout|fold[0-2])$'
(($#)) || set -- seed0/heldout
for choice in "$@"; do
  [[ "$choice" =~ $VALID ]] || {
    echo "ERROR: unknown YOLO26-X weights '$choice'; use seed<0-2>/<heldout|fold0|fold1|fold2>" >&2
    exit 1
  }
done
mapfile -t CHOICES < <(printf '%s\n' "$@" | sort -u)
YOLO=()
for choice in "${CHOICES[@]}"; do YOLO+=("yolo26x_${choice/\//_}"); done
TAG=$(printf '+%s' "${YOLO[@]#yolo26x_}")
BASE="${BASE:-$SCRATCH/runs/baseline-v2-${TAG:1}}"
NEW=("${YOLO[@]}" rfdetr_l_base rfdetr_l_comp)

checkpoint() {  # <detector name> -> its weights file
  case "$1" in
    yolo26x_*) local choice="${1#yolo26x_}"; echo "$YOLO26_DIR/${choice/_//}/last.pt" ;;
    rfdetr_l_base) echo "$RFDETR_BASE" ;;
    rfdetr_l_comp) echo "$RFDETR_COMP" ;;
  esac
}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v2/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for name in "${NEW[@]}"; do
  [[ -f "$(checkpoint "$name")" ]] || { echo "ERROR: missing $(checkpoint "$name")" >&2; exit 1; }
done
for file in "$PYTHON_X" "$PYTHON_BIN"; do
  [[ -e "$file" ]] || { echo "ERROR: missing $file" >&2; exit 1; }
done
for dir in "$ROOT_DIR" "$OLD/rfdetr/dets" "$OLD/yolox/dets"; do
  [[ -d "$dir" ]] || { echo "ERROR: missing folder $dir" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"
echo "detections in $RUN, baseline in $BASE"
# saved detections must come from the same weights (and tile size) as this run's
for name in "${NEW[@]}"; do
  weights="$(checkpoint "$name")"
  settings="$weights $(wc -c < "$weights" | tr -d ' ') bytes"
  [[ "$name" == rfdetr_* ]] && settings+=" tile $TILE"
  echo "weights $name: $settings"
  record="$RUN/$name/settings.txt"
  if [[ -f "$record" && "$(cat "$record")" != "$settings" ]]; then
    echo "ERROR: $RUN/$name was made with: $(cat "$record"). Use a new RUN and BASE." >&2
    exit 1
  fi
  mkdir -p "$RUN/$name"
  echo "$settings" > "$record"
done
"$PYTHON_X" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"

detect() {  # <name> <out dir> <extra write_detections arguments...>
  local name="$1" out="$2" backend=rfdetr
  shift 2
  local args=()
  args=(--checkpoint "$(checkpoint "$name")")
  [[ "$name" == yolo26x_* ]] && { backend=yolo26; args+=(--test-size 960); }
  # the RF-DETR .ckpt files need full unpickling: only use files you trust
  [[ "$backend" == rfdetr ]] && args+=(--param trust_checkpoint=true --param "tile=$TILE")
  "$PYTHON_X" -m trackan.track.write_detections --release-root "$ROOT_DIR" --split validate \
    --detector "$backend" --device cuda:0 --conf 0.05 "${args[@]}" --out "$out" "$@"
}

echo "=== two-chunk check: look for sensible precision and recall before trusting the rest"
for name in "${NEW[@]}"; do
  detect "$name" "$RUN/smoke/$name" --max-sequences 2 --overwrite
  echo "--- $name on two chunks"
  "$PYTHON_X" -m trackan.score.detect --release-root "$ROOT_DIR" --split validate \
    --detections "$RUN/smoke/$name" --max-sequences 2
done

for name in "${NEW[@]}"; do
  echo "=== detections: $name"
  detect "$name" "$RUN/$name/dets" --skip-existing
done
for name in rfdetr yolox; do  # unchanged copies of the v1 detections
  mkdir -p "$RUN/$name/dets"
  cp -p "$OLD/$name/dets/"*.txt "$RUN/$name/dets/"
done

echo "=== freeze baseline v2"
CONFIG="$BASE/config.json"  # baselines/v2/config.json plus the chosen YOLO26-X weights
mkdir -p "$BASE"
"$PYTHON_BIN" -c 'import json, sys
config = json.load(open(sys.argv[1]))
config["detectors"] += sys.argv[3:]
json.dump(config, open(sys.argv[2], "w"), indent=1)' baselines/v2/config.json "$CONFIG" "${YOLO[@]}"
"$PYTHON_BIN" -m trackan.score.baseline freeze --config "$CONFIG" \
  --name ft23-validate --release-root "$ROOT_DIR" --dets-run "$RUN" --base "$BASE"
"$PYTHON_BIN" -m trackan.score.baseline table --config "$CONFIG" \
  --base "$BASE" --out "$BASE/BASELINE.md"
echo "Done. Table: $BASE/BASELINE.md (compare and errors on it need --config $CONFIG)"
