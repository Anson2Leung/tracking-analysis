#!/usr/bin/env bash
set -euo pipefail

REV=ecc878f68693a4b69761fe86553de170cb854c63
DIR=data/fish-tracking-coco-tools

[ -d "$DIR" ] || git clone https://github.com/Lukas-Moroz/fish-tracking-coco-tools "$DIR"
git -C "$DIR" checkout -q "$REV"
rm -rf data/demo_001

python3 "$DIR/release_dataset.py" build "$DIR/examples/dataset" --release-id demo_001 --output data/demo_001/private
python3 "$DIR/release_dataset.py" participants data/demo_001/private --output data/demo_001/participants