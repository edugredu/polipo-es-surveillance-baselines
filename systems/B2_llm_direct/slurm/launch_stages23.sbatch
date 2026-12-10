#!/bin/bash
#SBATCH --job-name=polipo_b2_launch23
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=systems/B2_llm_direct/logs/launch23_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/launch23_%j.err
# Submitted with --dependency=afterok:<stage-1 jobs>; applies the selection rule and submits stages 2-3.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/gplsi/egrande/polipos}"
python3 systems/B2_llm_direct/launch_stages23.py
