#!/bin/bash
#SBATCH --job-name=lila_download_fish
#SBATCH --output=lila_download_fish_%j.log
#SBATCH --error=lila_download_fish_%j.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

output_dir="${1:?Usage: sbatch scripts/download_community_fish.slurm /path/to/destination [downloader options]}"
shift

if ! command -v aws >/dev/null 2>&1; then
    if command -v module >/dev/null 2>&1; then
        module load awscli || true
    fi
fi

if ! command -v aws >/dev/null 2>&1; then
    echo "AWS CLI is required for the LILA image download and was not found on PATH." >&2
    echo "Check the cluster's available module name with: module spider awscli" >&2
    echo "Then load that module in this script or make 'aws' available before submitting." >&2
    exit 1
fi

echo "Starting LILA Community Fish download on $(hostname) at $(date)"
echo "Download destination: ${output_dir}"
uv run python scripts/download_community_fish.py --out "${output_dir}" "$@"
echo "Job finished at $(date)"
