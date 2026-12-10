#!/bin/bash
#SBATCH --job-name=polipo_b1_one
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=systems/B1_encoder_cls/logs/one_%A_%a.out
#SBATCH --error=systems/B1_encoder_cls/logs/one_%A_%a.err
# One candidate, the three pre-registered seeds (array index). Set MODEL, SIZE, MODE, EXTRA.
source systems/B1_encoder_cls/slurm/common.sh
export HF_HUB_OFFLINE=1
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID}]}
"${PY}" systems/B1_encoder_cls/train.py --model "${MODEL}" --size "${SIZE}" --mode "${MODE}" --seed "${SEED}" ${EXTRA:-}
