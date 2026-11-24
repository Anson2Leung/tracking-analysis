#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: get_yolox_checkpoint.sh [MODEL] [--url URL] [--out-dir DIR] [--force]

Download an official YOLOX model-zoo checkpoint. MODEL defaults to yolox_s.
Supported models: yolox_s, yolox_m, yolox_l, yolox_x, yolox_darknet.
Use --url to download a checkpoint from another URL.
EOF
}

model="yolox_s"
out_dir="$PWD"
url=""
force=0
model_set=0

while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --url)
            (($# >= 2)) || { echo "Missing value for --url" >&2; exit 2; }
            url="$2"; shift 2 ;;
        --out-dir)
            (($# >= 2)) || { echo "Missing value for --out-dir" >&2; exit 2; }
            out_dir="$2"; shift 2 ;;
        --force) force=1; shift ;;
        --*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)
            ((model_set == 0)) || { echo "Only one model name may be supplied" >&2; exit 2; }
            model="$1"; model_set=1; shift ;;
    esac
done

case "$model" in
    yolox_s|yolox_m|yolox_l|yolox_x|yolox_darknet) ;;
    *) echo "Unsupported model: $model" >&2; usage >&2; exit 2 ;;
esac

if [[ -z "$url" ]]; then
    url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/${model}.pth"
fi

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
file_name="${url%%\?*}"
file_name="${file_name##*/}"
[[ -n "$file_name" ]] || { echo "Could not determine checkpoint filename from URL: $url" >&2; exit 2; }
mkdir -p -- "$out_dir"
destination="$out_dir/$file_name"
if [[ -e "$destination" && "$force" -eq 0 ]]; then
    echo "Checkpoint already exists: $destination (pass --force to replace it)" >&2
    exit 1
fi

curl --fail --location --output "$destination" "$url"
echo "Downloaded checkpoint to $destination"
echo "Official YOLOX model-zoo weights are generic pretrained weights, not fish-trained weights." >&2
