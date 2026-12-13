#!/bin/bash
#SBATCH --job-name=tile-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=tile-test-%j.out
#SBATCH --error=tile-test-%j.err

# Do the 704 px tiles cause RF-DETR-L's low scores on the competition images? Runs both RF-DETR-L
# checkpoints on tiles and on the whole frame (tile 0) and prints the detection score of each.
# The chunks are the labeled validation chunks other than the held-out 0306 and 0507, so those two
# are not used to choose a setting. The checkpoints may have trained on some of them: compare the
# tile settings with each other, not with held-out scores. From the repository root:
#   sbatch scripts/tile_test.slurm
# Finished detections are kept, so a stopped job can be submitted again.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_BIN (scoring), PYTHON_X (detection), COMP,
# OUT, CHUNKS, TILES (tile sizes; 0 = whole frame).

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
PYTHON_X="${PYTHON_X:-$SCRATCH/detx-env/bin/python}"
COMP="${COMP:-$SCRATCH/Competition_Dataset}"
OUT="${OUT:-$SCRATCH/runs/tile-test}"
CHUNKS="${CHUNKS:-0102 0304 0501 0503 0504 0506}"
TILES="${TILES:-704 0}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d src/trackan ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }
for model in base comp; do
  [[ -f "$SCRATCH/RFDETR_X/${model}_last.ckpt" ]] || {
    echo "ERROR: missing $SCRATCH/RFDETR_X/${model}_last.ckpt" >&2; exit 1; }
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_X" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"

for model in base comp; do
  for tile in $TILES; do
    dets="$OUT/$model-$tile/dets"
    echo "=== RF-DETR-L $model, tile $tile"
    # the .ckpt files need full unpickling: only use files you trust
    "$PYTHON_X" -m trackan.track.write_detections --release-root "$COMP" --split validate \
      --chunks $CHUNKS --detector rfdetr --checkpoint "$SCRATCH/RFDETR_X/${model}_last.ckpt" \
      --device cuda:0 --conf 0.05 --param trust_checkpoint=true --param "tile=$tile" \
      --skip-existing --out "$dets"
    "$PYTHON_BIN" -m trackan.score.detect --release-root "$COMP" --split validate \
      --chunks $CHUNKS --detections "$dets" --conf 0.5 --sweep-conf
  done
done
echo "Done. Detections: $OUT/<model>-<tile>/dets; the scores are in this log."
