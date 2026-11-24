#!/bin/bash
#SBATCH --job-name=download_viame
#SBATCH --output=download_%j.log
#SBATCH --error=download_%j.err
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

output_dir="${1:?Usage: sbatch scripts/download_viame.slurm /path/to/destination}"
shift

echo "Starting Girder download job on $(hostname) at $(date)"
echo "Download destination: ${output_dir}"
uv run --with girder-client python scripts/downloadfishtrack.py --out "${output_dir}" "$@"
echo "Job finished at $(date)"
