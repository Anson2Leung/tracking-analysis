#!/bin/bash
# A separate environment for the YOLO26-X and RF-DETR-L weights, so the one behind the frozen
# baseline stays as it is. Run once on a Koa login node (needs internet), from anywhere:
#   bash scripts/setup_detx_env.sh
set -Eeuo pipefail

SCRATCH="${SCRATCH:-/home/ansonl32/koa_scratch}"
BASE_PYTHON="${BASE_PYTHON:-$SCRATCH/fishtrack23-env/bin/python}"
ENV_DIR="${ENV_DIR:-$SCRATCH/detx-env}"

"$BASE_PYTHON" -m venv "$ENV_DIR"
"$ENV_DIR/bin/pip" install --upgrade pip
# the versions the weights were trained with; ultralytics is AGPL-3.0
"$ENV_DIR/bin/pip" install "rfdetr==1.12.1" "ultralytics==8.4.183" ijson matplotlib scipy pillow
"$ENV_DIR/bin/python" -c "import rfdetr, torch, ultralytics; print('ok, torch', torch.__version__)"
