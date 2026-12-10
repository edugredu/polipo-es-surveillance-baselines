#!/bin/bash
#SBATCH --job-name=b2s3_qwen
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=systems/B2_llm_direct/logs/s3qwen_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/s3qwen_%j.err
# Stage 3 (descriptive), Qwen3.6-27B best stage-1 configuration (steps, thinking on, k = 1) on the evaluation fold.
# The bundle (stages23_bundle.sbatch) ran Qwen's second-ranked configuration (direct, thinking on) by a transcription
# error; this job runs the configuration named in predictions/STAGE1_SELECTION.txt. Deviation recorded in README.md.
source systems/B2_llm_direct/slurm/common.sh
export HF_HUB_OFFLINE=1
"${PY}" systems/B2_llm_direct/run.py --model Qwen/Qwen3.6-27B --tp 4 --prompt steps --thinking on --samples 1 --cases holdout
