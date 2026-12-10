#!/bin/bash
#SBATCH --job-name=polipo_b2_smoke
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=systems/B2_llm_direct/logs/smoke_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/smoke_%j.err
# Load test (non-clinical prompt). Set MODEL and TP; request --gres=gpu:nvidia_rtx_pro_6000:${TP} at submission.
source systems/B2_llm_direct/slurm/common.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${PY}" systems/B2_llm_direct/smoke_load.py "${MODEL}" "${TP}"
