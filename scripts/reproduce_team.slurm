#!/bin/bash
#SBATCH --job-name=repro-team
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=repro-team-%j.out
#SBATCH --error=repro-team-%j.err

# Run the RF-DETR-L checkpoints ($SCRATCH/RFDETR_X/base_last.ckpt, comp_last.ckpt, 704 px tiles, as
# in baseline v2) and the YOLO26-X held-out weights (960 px, as the team does) on the competition
# chunks 0306 and 0507, track with the team's ByteTrack, and freeze baseline v3: every tracker on
# the oracle and on every model. From the repository root:
#   sbatch scripts/reproduce_team.slurm
#   SEEDS="0 1 2" sbatch scripts/reproduce_team.slurm                  # the YOLO26-X mean
# Optional: if you also hold the team's own RF-DETR-L file (perframe_heldout.pth), name it and the
# run adds the team's whole-frame 864 px path and checks the team's published numbers (detection
# F1 0.943, IDF1 0.989 at threshold 0.65):
#   RFDETR_TEAM=/path/to/perframe_heldout.pth sbatch scripts/reproduce_team.slurm
# CAUTION: comp_last.ckpt was trained on competition data; whether it saw chunks 0306 and 0507 is
# not known here, so its scores on them may be optimistic.
# Finished detections are kept, so a stopped job can be submitted again.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN (tracking, scoring), PYTHON_X (detection),
# RFDETR_BASE, RFDETR_COMP, TILE (default 704), RFDETR_TEAM (optional), YOLO26_DIR (folder with seed<N>/heldout/last.pt), SEEDS (default "0";
# must include 0, the seed baseline v3 uses),
# COMP (competition release root), RUN (detections), BASE (frozen baseline), CHUNKS.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
PYTHON_X="${PYTHON_X:-$SCRATCH/detx-env/bin/python}"
YOLO26_DIR="${YOLO26_DIR:-$SCRATCH/YOLO26_L}"
COMP="${COMP:-$SCRATCH/Competition_Dataset}"
RUN="${RUN:-$SCRATCH/runs/comp-heldout-team}"
BASE="${BASE:-$SCRATCH/runs/baseline-v3}"
CHUNKS="${CHUNKS:-0306 0507}"
SEEDS="${SEEDS:-0}"
RFDETR_BASE="${RFDETR_BASE:-$SCRATCH/RFDETR_X/base_last.ckpt}"
RFDETR_COMP="${RFDETR_COMP:-$SCRATCH/RFDETR_X/comp_last.ckpt}"
TILE="${TILE:-704}"
OUT="$SCRATCH/runs/reproduce"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f baselines/v3/config.json ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for f in "$RFDETR_BASE" "$RFDETR_COMP"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
[[ -z "${RFDETR_TEAM:-}" || -f "$RFDETR_TEAM" ]] || { echo "ERROR: missing RFDETR_TEAM=$RFDETR_TEAM" >&2; exit 1; }
for seed in $SEEDS; do
  [[ -f "$YOLO26_DIR/seed$seed/heldout/last.pt" ]] || {
    echo "ERROR: missing $YOLO26_DIR/seed$seed/heldout/last.pt" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_X" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"
ls -l "$RFDETR_BASE" "$RFDETR_COMP"

echo "=== chunks of the competition release (every chunk to score must be complete)"
"$PYTHON_BIN" -m trackan.data.stats "$COMP" --list | grep -E "chunk|---|$(echo $CHUNKS | tr ' ' '|')"

"$PYTHON_BIN" - "$COMP" $CHUNKS <<'PY'
import sys
from trackan.data.stats import list_chunks

rows = {r["chunk"]: r for r in list_chunks([sys.argv[1]]) if r["split"] == "validate"}
bad = [c for c in sys.argv[2:] if c not in rows or not rows[c]["labeled"]
       or rows[c]["with_image"] != rows[c]["frames"]]
if bad:
    sys.exit(f"ERROR: chunks {bad} are missing, unlabeled or lack frame images: no reproduction possible")
PY

detect() {  # <out dir> <write_detections arguments...>
  local out="$1"; shift
  "$PYTHON_X" -m trackan.track.write_detections --release-root "$COMP" --split validate \
    --chunks $CHUNKS --device cuda:0 --skip-existing --out "$out" "$@"
}
for name in rfdetr_l_base rfdetr_l_comp; do
  echo "=== $name (704 px tiles, floor 0.05; the .ckpt files need full unpickling: trusted files only)"
  ckpt="$RFDETR_BASE"; [[ "$name" == rfdetr_l_comp ]] && ckpt="$RFDETR_COMP"
  detect "$RUN/$name/dets" --detector rfdetr --checkpoint "$ckpt" --conf 0.05 \
    --param trust_checkpoint=true --param "tile=$TILE"
done
if [[ -n "${RFDETR_TEAM:-}" ]]; then
  echo "=== RF-DETR-L, the team's way (864 px, whole frame, batch 8, scores 0.1 and up)"
  detect "$RUN/rfdetr_l_team/dets" --detector rfdetr_team --checkpoint "$RFDETR_TEAM"
fi
for seed in $SEEDS; do
  echo "=== YOLO26-X seed $seed (960 px, NMS head, iou 0.7, floor 0.01)"
  name=yolo26x_seed${seed}_heldout
  detect "$RUN/$name/dets" --detector yolo26 --checkpoint "$YOLO26_DIR/seed$seed/heldout/last.pt" \
    --test-size 960 --conf 0.01
done

reproduce() {  # <detector name> <extra reproduce arguments...>
  local name="$1"; shift
  "$PYTHON_BIN" -m trackan.score.reproduce --release-root "$COMP" --split validate \
    --chunks $CHUNKS --dets "$RUN/$name/dets" --out "$OUT/$name" "$@"
}
for name in rfdetr_l_base rfdetr_l_comp; do
  echo "=== $name: the team's ByteTrack sweep (no published numbers to compare with)"
  reproduce "$name"
done
if [[ -n "${RFDETR_TEAM:-}" ]]; then
  echo "=== the team's RF-DETR-L: the team's ByteTrack, no gap filling and with gap filling"
  reproduce rfdetr_l_team --published 0.943 0.989 --at 0.65
  "$PYTHON_BIN" -m trackan.score.reproduce --release-root "$COMP" --split validate --chunks $CHUNKS \
    --dets "$RUN/rfdetr_l_team/dets" --fill-gaps --published 0.943 0.989 --at 0.65 \
    --out "$OUT/rfdetr_l_team_filled"
fi
for seed in $SEEDS; do
  echo "=== YOLO26-X seed $seed: the team's ByteTrack sweep"
  reproduce "yolo26x_seed${seed}_heldout"
done

echo "=== freeze baseline v3 (oracle and both models, every tracker at 0.65)"
"$PYTHON_BIN" -m trackan.score.baseline freeze --config baselines/v3/config.json \
  --name comp-heldout --release-root "$COMP" --dets-run "$RUN" --base "$BASE"
"$PYTHON_BIN" -m trackan.score.baseline table --config baselines/v3/config.json \
  --base "$BASE" --out "$BASE/BASELINE.md"
echo "Done. Reproduction: $OUT/<detector>/reproduce.md. Baseline table: $BASE/BASELINE.md"
