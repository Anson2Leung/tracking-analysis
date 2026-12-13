#!/bin/bash
#SBATCH --job-name=compare-team
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=compare-team-%j.out
#SBATCH --error=compare-team-%j.err

# Runs the team's own code (their `cdc` package) and ours on the same frames and compares every
# stage: ByteTrack, gap filling, box clean-up, tracking score, and the real RF-DETR-L model
# (box and score values, then tracked end to end). From the repository root:
#   TEAM_SRC=/path/to/CDC-Challenge-2026/src RFDETR_TEAM=/path/to/perframe_heldout.pth \
#     sbatch scripts/compare_team_koa.slurm
# TEAM_SRC is a folder that holds the team's `cdc` package (a clone of their repository at
# `main`, or `git archive origin/main src/cdc | tar -x`). Nothing of it is changed or copied.
# Needs the detections of scripts/reproduce_team.slurm (DETS) for stages 1 to 6.
# Do not `git pull` while the job runs: it reads the code from the repository.
#
# Settings (environment variables): SCRATCH, PYTHON_X, COMP, CHUNKS, DETS, TEAM_SRC, RFDETR_TEAM.

set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
PYTHON_X="${PYTHON_X:-$SCRATCH/detx-env/bin/python}"
COMP="${COMP:-$SCRATCH/Competition_Dataset}"
CHUNKS="${CHUNKS:-0306 0507}"
DETS="${DETS:-$SCRATCH/runs/comp-heldout-team/rfdetr_l_team/dets}"
OUT="${OUT:-$SCRATCH/runs/compare-team}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -d "${TEAM_SRC:-}/cdc" ]] || { echo "ERROR: set TEAM_SRC to the folder holding the team's cdc package" >&2; exit 1; }
[[ -f "${RFDETR_TEAM:-}" ]] || { echo "ERROR: set RFDETR_TEAM to the team's perframe_heldout.pth" >&2; exit 1; }
[[ -d "$DETS" ]] || { echo "ERROR: missing $DETS (run scripts/reproduce_team.slurm first)" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_X" -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda() + 1"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(git rev-parse --short HEAD)"
echo "team code: $(git -C "$TEAM_SRC/.." log -1 --format=%h 2>/dev/null || echo 'not a git checkout')"

mkdir -p "$OUT"
"$PYTHON_X" -m trackan.score.compare_team --team-src "$TEAM_SRC" --release-root "$COMP" \
  --split validate --chunks $CHUNKS --dets "$DETS" --rfdetr-checkpoint "$RFDETR_TEAM" \
  --device cuda:0 | tee "$OUT/compare_team.md"
echo "Done. Table: $OUT/compare_team.md (the exit status is 1 if any stage differs)"
