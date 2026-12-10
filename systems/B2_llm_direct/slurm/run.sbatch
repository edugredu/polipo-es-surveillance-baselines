#!/bin/bash
#SBATCH --job-name=polipo_b2_run
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=systems/B2_llm_direct/logs/run_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/run_%j.err
# One model, several configurations in one load. Set MODEL, PROMPTS, THINKING, CASES, SAMPLES (and EXTRA).
# Submit with --gres=gpu:a100-40gb:<TP_OF[MODEL]>.
source systems/B2_llm_direct/slurm/common.sh
export HF_HUB_OFFLINE=1
TP="${TP:-${TP_OF[$MODEL]}}"
"${PY}" systems/B2_llm_direct/run.py --model "${MODEL}" --tp "${TP}" --prompt "${PROMPTS}" --thinking "${THINKING:-na}" \
  --cases "${CASES}" --samples "${SAMPLES:-1}" ${EXTRA:-}
