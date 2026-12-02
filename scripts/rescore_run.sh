#!/bin/bash
# Re-score a finished evaluation run without touching it: link its saved detections and tracks
# into a new folder, then run the oracle, score and report stages there (all CPU-only).
#
#   source ~/koa_env.sh
#   RELEASE_ROOT=$ROOT SPLIT=validate DETECTORS="yolox rfdetr" \
#   TRACKERS="iou boxmot:bytetrack boxmot:ocsort" \
#   bash scripts/rescore_run.sh $SCRATCH/runs/comp-validate-e10 $SCRATCH/runs/comp-validate-e10-v2
#
# Optional: CONF_FROM_DIR=<run folder> freezes each detector's detection cut-off at the
# best_conf of that run (see run_tracking_test.slurm). Takes the same settings as that script.
# Needs no GPU. Never writes into SRC: scores, detection_score.json and reports are not linked.
set -Eeuo pipefail
SRC="${1:?usage: rescore_run.sh SRC_RUN_DIR NEW_RUN_DIR}"
DST="${2:?usage: rescore_run.sh SRC_RUN_DIR NEW_RUN_DIR}"
[[ -d "$SRC" ]] || { echo "ERROR: no such run folder: $SRC" >&2; exit 1; }
[[ ! -e "$DST" ]] || { echo "ERROR: $DST already exists; pick a new name" >&2; exit 1; }
mkdir -p "$DST"
for detector_dir in "$SRC"/*/; do
  name="$(basename "$detector_dir")"
  [[ -d "$detector_dir/dets" || -d "$detector_dir/tracks" ]] || continue
  mkdir -p "$DST/$name"
  for part in dets tracks; do
    [[ -d "$detector_dir/$part" ]] && cp -rs "$(realpath "$detector_dir/$part")" "$DST/$name/$part"
  done
  rm -rf "$DST/$name/dets/.ipynb_checkpoints"
done
echo "Linked detections and tracks from $SRC into $DST"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGES="oracle score report" bash "$HERE/src/trackan/track/run_tracking_test.slurm" "$DST"
