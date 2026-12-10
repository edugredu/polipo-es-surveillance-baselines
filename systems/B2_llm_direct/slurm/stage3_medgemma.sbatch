#!/bin/bash
#SBATCH --job-name=polipo_b2_s3mg
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=systems/B2_llm_direct/logs/s3medgemma_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/s3medgemma_%j.err
# Stage 3 (descriptive): MedGemma's best stage-1 configuration, k = 1, evaluation fold.
source systems/B2_llm_direct/slurm/common.sh
export HF_HUB_OFFLINE=1
"${PY}" systems/B2_llm_direct/run.py --model google/medgemma-27b-text-it --tp 2 --prompt steps_fewshot --thinking na --samples 1 --cases holdout
