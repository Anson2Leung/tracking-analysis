#!/bin/bash
#SBATCH --job-name=tracking-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=tracking-test-%j.out
#SBATCH --error=tracking-test-%j.err

set -Eeuo pipefail

# Test the tracking side of the pipeline end to end on Koa:
#
#   check   -> verify the environment (imports, GPU, paths) in seconds
#   oracle  -> track the ground-truth boxes and score them (must be ~perfect; proves the
#              tracking and scoring code works, independent of any detector)
#   detect  -> write det files with the trained YOLOX model (needs a GPU)
#   track   -> track those det files with each tracker in TRACKERS
#   score   -> score every tracker (HOTA, MOTA, IDF1) and print a summary
#
# Submit from the repository root (SLURM runs a staged copy of this script):
#   sbatch src/trackan/track/run_tracking_test.slurm [OUT_DIR]
# Without a GPU (login/interactive node), run only the stages that do not need one:
#   STAGES="check oracle" bash src/trackan/track/run_tracking_test.slurm [OUT_DIR]
#
# GPU type: any Koa GPU works. The job tests the assigned GPU before detection; if the torch in
# PYTHON_BIN (cu130, needs compute capability >= 7.5) cannot run on it, as on the V100 (CC 7.0),
# it automatically uses a cu126 torch from TORCH_FALLBACK_DIR, installing it there on first use.
# To avoid the install, run once on a login node (version = your torch's, e.g. 2.14.1):
#   uv pip install --python $PYTHON_BIN --target $SCRATCH/torch-cu126 torch==<version> torchvision \
#       --index-url https://download.pytorch.org/whl/cu126
# Koa GPUs: NV-A30 (ampere), NV-RTX-A4000 (ampere), NV-RTX5000 (turing), NV-V100-SXM2 (volta).
# To restrict the GPU type, pass options to sbatch (they beat the #SBATCH lines), for example:
#   sbatch --constraint="ampere&no_mig" ...   # skip V100 and MIG slices, no fallback needed
#   sbatch --gres=gpu:NV-A30:1 ...            # a specific type
# List what Koa offers with: sinfo -p gpu -o '%N %G %f'
#
# Settings (environment variables, all optional; pass with sbatch --export=ALL,NAME=value):
#   RELEASE_ROOT     release root holding manifest.json (default: shard_4 of the clean data)
#   SPLIT            release split to evaluate (default: validate)
#   PYTHON_BIN       python of the environment with trackan installed (default: fishtrack23-env)
#   DETECTORS        detectors to compare (default: "yolox rfdetr"); each writes its own
#                    $OUT_DIR/<detector>/{dets,tracks,scores}
#   YOLOX_REPO       Megvii YOLOX checkout, put on PYTHONPATH for the yolox detector only
#   EXP_FILE         YOLOX experiment file     CHECKPOINT   trained checkpoint (best_ckpt.pth)
#   RFDETR_CHECKPOINT  RF-DETR checkpoint (checkpoint_best_total.pth from train_rfdetr.slurm)
#   BYTETRACK_REPO   ByteTrack checkout, put on PYTHONPATH for the bytetrack tracker only;
#                    it also needs lap and cython_bbox installed in PYTHON_BIN's environment.
#                    Unset or broken: bytetrack is skipped and the other trackers still run.
#   TRACKERS         trackers to run (default: "bytetrack"). Any of: bytetrack, iou,
#                    boxmot:<name> (ocsort, bytetrack, botsort, ...; needs `uv sync --extra trackers`),
#                    package.module:factory
#   TRACKER_ARGS     extra run_tracker arguments for every tracker, and TRACKER_ARGS_<name> for one
#                    tracker (<name> = the spec with non-alphanumerics as "_"), for example
#                    TRACKER_ARGS_boxmot_ocsort="--tracker-param max_age=60"
#   STAGES           stages to run (default: "check oracle detect track score report"). Trying a new
#                    tracker on existing detections only needs STAGES="track score report".
#   MAX_SEQUENCES    only the first N chunks by id (smoke runs)
#   MISSING_ANNOTATIONS  chunks without annotations.json: skip (default), empty or error
#   BOOTSTRAP        resamples for the report's confidence intervals (default 1000, 0 = off)
#   ORACLE_MIN_IDF1  the release's own identities scored as tracks must reach this IDF1, or the
#                    job fails (default: 0.999; it checks the loader and scoring, not a tracker)
#   TORCH_FALLBACK_DIR / TORCH_FALLBACK_INDEX  where the fallback torch lives / installs from
#   UV_BIN           uv used to install the fallback torch (default: uv on PATH, else ~/.local/bin/uv;
#                    pip in PYTHON_BIN is used only when uv is missing)
#   SCRATCH          your scratch directory (default /home/ansonl32/koa_scratch); `source ~/koa_env.sh`
#   DET_CONF         confidence cut-off for the detection score SD (default 0.5)
#   CONF_FROM_DIR    a finished run folder: each detector's cut-off is frozen at the best_conf in
#                    $CONF_FROM_DIR/<detector>/detection_score.json (needs --sweep-conf there),
#                    instead of DET_CONF. Choose it on validation, then score other splits with it.
#   NO_BOUNDS_CHECK  1 = do not treat boxes outside the image as invalid (Document 04 does; the
#                    default counts them as false positives, with 0.5 px of tolerance)
#   SKIP_DETECTION_SCORE  1 = leave out the detection score in the score stage (tracker-only runs
#                    on saved detections; the detection score does not depend on the tracker)
#   DETECT_ARGS      extra arguments for trackan.track.write_detections, for example "--conf 0.05"

# A setting passed but empty usually means a variable was unset in the submitting shell (for
# example RELEASE_ROOT=$ROOT without `source ~/koa_env.sh`). The defaults below would hide that
# and silently evaluate other data, so stop instead.
for var in SCRATCH CONF_FROM_DIR RELEASE_ROOT SPLIT PYTHON_BIN DETECTORS EXP_FILE CHECKPOINT RFDETR_CHECKPOINT YOLOX_REPO; do
  if [[ -n "${!var+set}" && -z "${!var}" ]]; then
    echo "ERROR: $var was passed but is empty; a variable was probably unset in the shell you" \
      "submitted from. Run 'source ~/koa_env.sh', check with 'echo \$SCRATCH \$ROOT', and resubmit." >&2
    exit 1
  fi
done

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
OUT_DIR="${1:-$SCRATCH/runs/tracking-test-${SLURM_JOB_ID:-local}}"
RELEASE_ROOT="${RELEASE_ROOT:-$SCRATCH/fishtrack23_clean/data/shard_4}"
SPLIT="${SPLIT:-validate}"
PYTHON_BIN="${PYTHON_BIN:-$SCRATCH/fishtrack23-env/bin/python}"
YOLOX_REPO="${YOLOX_REPO:-$HOME/YOLOX}"
EXP_FILE="${EXP_FILE:-$YOLOX_REPO/exps/example/custom/yolox_s-fishtrack23.py}"
CHECKPOINT="${CHECKPOINT:-$SCRATCH/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth}"
RFDETR_CHECKPOINT="${RFDETR_CHECKPOINT:-$SCRATCH/RFDETR_outputs/rfdetr_small-fishtrack23/checkpoint_best_total.pth}"
DETECTORS="${DETECTORS:-yolox rfdetr}"
BYTETRACK_REPO="${BYTETRACK_REPO:-}"
TRACKERS="${TRACKERS:-bytetrack}"
STAGES="${STAGES:-check oracle detect track score report}"
MAX_SEQUENCES="${MAX_SEQUENCES:-}"
MISSING_ANNOTATIONS="${MISSING_ANNOTATIONS:-skip}"
TRACKER_ARGS="${TRACKER_ARGS:-}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
ORACLE_MIN_IDF1="${ORACLE_MIN_IDF1:-0.999}"
DETECT_ARGS="${DETECT_ARGS:-}"
SKIP_DETECTION_SCORE="${SKIP_DETECTION_SCORE:-0}"
NO_BOUNDS_CHECK="${NO_BOUNDS_CHECK:-0}"
DET_CONF="${DET_CONF:-0.5}"
CONF_FROM_DIR="${CONF_FROM_DIR:-}"
TORCH_FALLBACK_DIR="${TORCH_FALLBACK_DIR:-$SCRATCH/torch-cu126}"
TORCH_FALLBACK_INDEX="${TORCH_FALLBACK_INDEX:-https://download.pytorch.org/whl/cu126}"
UV_BIN="${UV_BIN:-$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")}"

# SLURM runs a staged copy of this script, so work from where sbatch was invoked.
[[ -d "${SLURM_SUBMIT_DIR:-}" ]] && cd "$SLURM_SUBMIT_DIR"  # unset or stale (interactive session): stay put

# Arguments that choose the same chunks in every command (detect, track and both scorers).
SEQ_ARGS=(--missing-annotations "$MISSING_ANNOTATIONS")
SCORE_ARGS=()
[[ "$NO_BOUNDS_CHECK" == 1 ]] && SCORE_ARGS+=(--no-bounds-check)
[[ -n "$MAX_SEQUENCES" ]] && SEQ_ARGS+=(--max-sequences "$MAX_SEQUENCES")

want() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo; echo "=== $* ($(date +%H:%M:%S)) ==="; }
die() { echo "ERROR: $*" >&2; exit 1; }

# GPU preflight. The torch in PYTHON_BIN may have no kernels for the GPU Slurm assigned (the
# cu130 build needs compute capability >= 7.5, but Koa also has a V100 at 7.0). When that
# happens, switch to a torch build with older kernels installed in TORCH_OVERLAY (put first on
# PYTHONPATH, so nothing in PYTHON_BIN's environment changes), installing it on first use.
GPU_CHECKED=0
TORCH_OVERLAY=""
gpu_test() {
  PYTHONPATH="${TORCH_OVERLAY:+$TORCH_OVERLAY:}${PYTHONPATH:-}" "$PYTHON_BIN" - <<'PY'
import sys
import torch

print("torch", torch.__version__, "| cuda build:", torch.version.cuda,
      "| cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("no GPU visible; run the detect stage on a GPU node", file=sys.stderr)
    raise SystemExit(2)
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"device: {name} (compute capability {major}.{minor})")
print("torch built for:", " ".join(torch.cuda.get_arch_list()))
try:
    # Definitive test: launch a real kernel on the device.
    value = (torch.ones(8, device="cuda") * 2).sum().item()
    torch.cuda.synchronize()
    assert value == 16.0
except Exception as error:  # noqa: BLE001 - any CUDA failure means "unusable"
    print(f"this torch cannot run kernels on {name}: {error}", file=sys.stderr)
    raise SystemExit(1)
print("GPU kernel test ok")
PY
}

gpu_preflight() {
  nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null \
    | sed 's/^/GPU: /' || echo "GPU: nvidia-smi unavailable"
  local rc=0
  gpu_test || rc=$?
  [[ "$rc" == 0 ]] && return 0
  [[ "$rc" == 2 ]] && die "no GPU visible to torch; the detect stage needs a GPU node"
  echo "NOTE: default torch cannot run on this GPU; trying the fallback build in $TORCH_FALLBACK_DIR"
  if [[ ! -f "$TORCH_FALLBACK_DIR/torch/version.py" ]]; then
    local version
    version="$("$PYTHON_BIN" -c "import torch; print(torch.__version__.split('+')[0])")"
    # Prefer uv (the environment is uv-managed and usually has no pip); use pip only as a backup.
    local install=()
    if [[ -x "$UV_BIN" ]]; then
      install=("$UV_BIN" pip install --python "$PYTHON_BIN")
    elif "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
      install=("$PYTHON_BIN" -m pip install)
    else
      die "cannot install the fallback torch: no uv at '$UV_BIN' (set UV_BIN) and no pip in" \
        "$PYTHON_BIN. Or resubmit with --constraint='ampere&no_mig' to avoid this GPU"
    fi
    install+=(--target "$TORCH_FALLBACK_DIR" "torch==$version" torchvision
      --index-url "$TORCH_FALLBACK_INDEX")
    echo "Installing torch==$version ($TORCH_FALLBACK_INDEX) into $TORCH_FALLBACK_DIR (one time)"
    "${install[@]}" \
      || die "fallback torch install failed (compute nodes may have no internet). Run once on a" \
        "login node: $(printf '%q ' "${install[@]}")  -- or resubmit with" \
        "--constraint='ampere&no_mig' to avoid this GPU"
  fi
  TORCH_OVERLAY="$TORCH_FALLBACK_DIR"
  gpu_test || die "fallback torch also cannot run on this GPU; resubmit with a different" \
    "--constraint (list GPUs: sinfo -p gpu -o '%N %G %f')"
}

[[ -x "$PYTHON_BIN" || -n "$(command -v "$PYTHON_BIN" 2>/dev/null)" ]] \
  || die "PYTHON_BIN not found: $PYTHON_BIN (set PYTHON_BIN to the environment with trackan installed)"
[[ -f "$RELEASE_ROOT/manifest.json" ]] || die "no manifest.json in RELEASE_ROOT: $RELEASE_ROOT"
mkdir -p "$OUT_DIR" 2>/dev/null || die "cannot create the output directory $OUT_DIR. If it" \
  "starts with /runs, \$SCRATCH was empty in the shell you submitted from: run" \
  "'source ~/koa_env.sh' and resubmit (expected: $SCRATCH/runs/<name>)."
echo "Job: ${SLURM_JOB_ID:-local}   Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Output directory: $OUT_DIR"
echo "Release: $RELEASE_ROOT ($SPLIT)   Stages: $STAGES   Detectors: $DETECTORS   Trackers: $TRACKERS"

# --- check ---------------------------------------------------------------------------------
HAVE_BYTETRACK=0
if want check; then
  step "check: environment"
  "$PYTHON_BIN" - <<'PY'
import sys
import trackan
import trackan.score.track
import trackan.track.write_detections
import trackan.track.run_tracker
import trackeval
print("python:", sys.executable)
print("trackan from:", trackan.__file__)
print("trackeval ok")
PY
  if want detect; then
    for detector in $DETECTORS; do
      case "$detector" in
        yolox)
          [[ -f "$EXP_FILE" ]] || die "EXP_FILE not found: $EXP_FILE"
          [[ -f "$CHECKPOINT" ]] || die "CHECKPOINT not found: $CHECKPOINT"
          PYTHONPATH="$YOLOX_REPO" "$PYTHON_BIN" -c \
            "import yolox.exp, yolox.utils; from yolox.data.data_augment import ValTransform"
          ;;
        rfdetr)
          [[ -f "$RFDETR_CHECKPOINT" ]] || die "RFDETR_CHECKPOINT not found: $RFDETR_CHECKPOINT"
          "$PYTHON_BIN" -c "import rfdetr; print('rfdetr ok')"
          ;;
        *) die "unknown detector $detector (use yolox, rfdetr)" ;;
      esac
    done
    gpu_preflight
    GPU_CHECKED=1
  fi
  if [[ " $TRACKERS " == *" bytetrack "* ]]; then
    if [[ -n "$BYTETRACK_REPO" ]] && PYTHONPATH="$BYTETRACK_REPO" "$PYTHON_BIN" -c \
      "from trackan.track.trackers import load_bytetrack; load_bytetrack(); print('bytetrack ok')"; then
      HAVE_BYTETRACK=1
    else
      echo "NOTE: bytetrack unavailable (set BYTETRACK_REPO to a ByteTrack checkout and install" \
        "lap and cython_bbox); it will be skipped."
    fi
  fi
else
  # Without the check stage, assume ByteTrack works if it was configured.
  [[ -n "$BYTETRACK_REPO" ]] && HAVE_BYTETRACK=1
fi

summarize() {
  "$PYTHON_BIN" - "$1" <<'PY'
import json
import sys
from pathlib import Path

# One row per OUT_DIR/<detector>/scores/<tracker>.json, labelled detector/tracker.
rows = []
for path in sorted(Path(sys.argv[1]).glob("*/scores/*.json")):
    combined = json.loads(path.read_text())["COMBINED"]
    rows.append((f"{path.parent.parent.name}/{path.stem}", combined))
print(f"{'detector/tracker':<28}{'IDF1':>8}{'HOTA':>8}{'MOTA':>8}{'DetA':>8}{'AssA':>8}{'IDSW':>8}")
for name, c in rows:
    print(
        f"{name:<28}{c['IDF1'] * 100:8.2f}{c['HOTA'] * 100:8.2f}{c['MOTA'] * 100:8.2f}"
        f"{c['DetA'] * 100:8.2f}{c['AssA'] * 100:8.2f}{c['IDSW']:8d}"
    )
PY
}

# --- oracle --------------------------------------------------------------------------------
# The oracle checks loading and scoring on the release's own boxes, so it never applies the
# Document 04 bounds rule (--no-bounds-check).
if want oracle; then
  step "oracle: the release's own identities as tracks -> score (the pipeline must be perfect)"
  "$PYTHON_BIN" -m trackan.track.run_tracker --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --from-release --tracker passthrough --out "$OUT_DIR/oracle/truth_tracks" --overwrite \
    "${SEQ_ARGS[@]}"
  "$PYTHON_BIN" -m trackan.score.track --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --tracks "$OUT_DIR/oracle/truth_tracks" --json "$OUT_DIR/oracle/scores/truth.json" \
    --metrics full --no-bounds-check "${SEQ_ARGS[@]}"
  "$PYTHON_BIN" - "$OUT_DIR/oracle/scores/truth.json" "$ORACLE_MIN_IDF1" <<'PY'
import json
import sys

idf1 = json.load(open(sys.argv[1]))["COMBINED"]["IDF1"]
minimum = float(sys.argv[2])
print(f"oracle IDF1 = {idf1:.4f} (minimum {minimum})")
if idf1 < minimum:
    raise SystemExit("oracle IDF1 is too low: loading, frame numbering or scoring is broken")
PY
  # Reference only, no gate: a tracker run on perfect boxes. It loses identities when frames
  # are missing, because fish move farther between the frames that remain.
  step "oracle reference: ground-truth boxes -> iou tracker -> score"
  "$PYTHON_BIN" -m trackan.track.run_tracker --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --from-release --tracker iou --out "$OUT_DIR/oracle/tracks" --overwrite "${SEQ_ARGS[@]}"
  "$PYTHON_BIN" -m trackan.score.track --release-root "$RELEASE_ROOT" --split "$SPLIT" \
    --tracks "$OUT_DIR/oracle/tracks" --json "$OUT_DIR/oracle/scores/iou.json" \
    --metrics full --no-bounds-check "${SEQ_ARGS[@]}"
fi

# --- detect --------------------------------------------------------------------------------
if want detect; then
  [[ "$GPU_CHECKED" == 1 ]] || gpu_preflight
  for detector in $DETECTORS; do
    step "detect: $detector det files (GPU)"
    case "$detector" in
      yolox)
        # shellcheck disable=SC2086
        PYTHONPATH="${TORCH_OVERLAY:+$TORCH_OVERLAY:}$YOLOX_REPO" "$PYTHON_BIN" \
          -m trackan.track.write_detections --release-root "$RELEASE_ROOT" \
          --split "$SPLIT" --out "$OUT_DIR/yolox/dets" --skip-existing \
          --exp-file "$EXP_FILE" --checkpoint "$CHECKPOINT" --device cuda:0 \
          "${SEQ_ARGS[@]}" $DETECT_ARGS
        ;;
      rfdetr)
        # shellcheck disable=SC2086
        PYTHONPATH="${TORCH_OVERLAY:+$TORCH_OVERLAY:}${PYTHONPATH:-}" "$PYTHON_BIN" \
          -m trackan.track.write_detections --release-root "$RELEASE_ROOT" \
          --split "$SPLIT" --out "$OUT_DIR/rfdetr/dets" --skip-existing \
          --detector rfdetr --checkpoint "$RFDETR_CHECKPOINT" --device cuda:0 \
          "${SEQ_ARGS[@]}" $DETECT_ARGS
        ;;
      *) die "unknown detector $detector (use yolox, rfdetr)" ;;
    esac
  done
fi

# --- track ---------------------------------------------------------------------------------
if want track; then
  for detector in $DETECTORS; do
    [[ -d "$OUT_DIR/$detector/dets" ]] \
      || die "no det files in $OUT_DIR/$detector/dets; run the detect stage first"
    for tracker in $TRACKERS; do
      name="${tracker//[:\/]/_}"
      step "track: $detector + $tracker"
      # Shared arguments plus the ones for this tracker (TRACKER_ARGS_<name>).
      tracker_var="TRACKER_ARGS_${tracker//[^A-Za-z0-9]/_}"
      # shellcheck disable=SC2206
      extra_args=($TRACKER_ARGS ${!tracker_var:-})
      if [[ "$tracker" == "bytetrack" ]]; then
        if [[ "$HAVE_BYTETRACK" != 1 ]]; then
          echo "skipping bytetrack (not available)"
          continue
        fi
        PYTHONPATH="$BYTETRACK_REPO" "$PYTHON_BIN" -m trackan.track.run_tracker \
          --release-root "$RELEASE_ROOT" --split "$SPLIT" --detections "$OUT_DIR/$detector/dets" \
          --tracker bytetrack --out "$OUT_DIR/$detector/tracks/$name" --overwrite \
          "${SEQ_ARGS[@]}" "${extra_args[@]}"
      else
        "$PYTHON_BIN" -m trackan.track.run_tracker \
          --release-root "$RELEASE_ROOT" --split "$SPLIT" --detections "$OUT_DIR/$detector/dets" \
          --tracker "$tracker" --out "$OUT_DIR/$detector/tracks/$name" --overwrite \
          "${SEQ_ARGS[@]}" "${extra_args[@]}"
      fi
    done
  done
fi

# --- score ---------------------------------------------------------------------------------
if want score; then
  step "score: detection SD, then HOTA / MOTA / IDF1"
  for detector in $DETECTORS; do
    if [[ -d "$OUT_DIR/$detector/dets" && "$SKIP_DETECTION_SCORE" != 1 ]]; then
      echo "--- $detector: detection score (mean F1 over IoU thresholds)"
      conf_args=(--conf "$DET_CONF")
      if [[ -n "$CONF_FROM_DIR" ]]; then
        [[ -f "$CONF_FROM_DIR/$detector/detection_score.json" ]]           || die "no $CONF_FROM_DIR/$detector/detection_score.json to take the cut-off from"
        conf_args=(--conf-from "$CONF_FROM_DIR/$detector/detection_score.json")
      fi
      "$PYTHON_BIN" -m trackan.score.detect --release-root "$RELEASE_ROOT" --split "$SPLIT" \
        --detections "$OUT_DIR/$detector/dets" "${conf_args[@]}" --sweep-conf \
        --json "$OUT_DIR/$detector/detection_score.json" "${SEQ_ARGS[@]}" ${SCORE_ARGS[@]+"${SCORE_ARGS[@]}"}
    fi
    [[ -d "$OUT_DIR/$detector/tracks" ]] \
      || die "no tracks in $OUT_DIR/$detector/tracks; run the track stage first"
    for tracks in "$OUT_DIR/$detector"/tracks/*/; do
      name="$(basename "$tracks")"
      echo "--- $detector / $name"
      "$PYTHON_BIN" -m trackan.score.track --release-root "$RELEASE_ROOT" --split "$SPLIT" \
        --tracks "$tracks" --json "$OUT_DIR/$detector/scores/$name.json" \
        --metrics full "${SEQ_ARGS[@]}" ${SCORE_ARGS[@]+"${SCORE_ARGS[@]}"}
    done
  done
  echo
  echo "Summary (combined over all sequences, percent):"
  summarize "$OUT_DIR" | tee "$OUT_DIR/summary.txt"
fi

# --- report --------------------------------------------------------------------------------
if want report; then
  step "report: detection and tracking tables, CSV files, plots"
  # One line under the report's title naming the job (its log is tracking-test-<job>.out) and the
  # settings, so a downloaded report.md can be matched to the run that wrote it.
  run_info="Job ${SLURM_JOB_ID:-local} (log tracking-test-${SLURM_JOB_ID:-local}.out),"
  run_info+=" $(date '+%Y-%m-%d %H:%M') on $(hostname), commit"
  run_info+=" $(git rev-parse --short HEAD 2>/dev/null || echo unknown); release $RELEASE_ROOT"
  run_info+=" ($SPLIT); stages: $STAGES; detectors: $DETECTORS"
  for detector in $DETECTORS; do
    case "$detector" in
      yolox) run_info+="; yolox checkpoint: $CHECKPOINT" ;;
      rfdetr) run_info+="; rfdetr checkpoint: $RFDETR_CHECKPOINT" ;;
    esac
  done
  want detect || run_info+=" (detect stage not run: detections came from an earlier job)"
  run_info+="; trackers: $TRACKERS"
  [[ -n "$CONF_FROM_DIR" ]] && run_info+="; detection cut-off frozen from $CONF_FROM_DIR"
  for tracker in $TRACKERS; do
    tracker_var="TRACKER_ARGS_${tracker//[^A-Za-z0-9]/_}"
    [[ -n "${!tracker_var:-}" ]] && run_info+="; $tracker args: ${!tracker_var}"
  done
  [[ -n "$TRACKER_ARGS" ]] && run_info+="; args for all trackers: $TRACKER_ARGS"
  "$PYTHON_BIN" -m trackan.score.report "$OUT_DIR" --plots --bootstrap "$BOOTSTRAP" \
    --run-info "$run_info"
fi

echo
echo "Done. Results are in $OUT_DIR (report.md, detection.csv, tracking.csv, per_sequence.csv)"
