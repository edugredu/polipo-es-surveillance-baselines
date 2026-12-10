#!/bin/bash
#SBATCH --job-name=polipo_b1_grid
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-20
#SBATCH --output=systems/B1_encoder_cls/logs/grid_%A_%a.out
#SBATCH --error=systems/B1_encoder_cls/logs/grid_%A_%a.err
# Pre-registered grid: every candidate x seed, MODE (default cv4: selection inside folds 0-3).
# Array index = candidate * 3 + seed index (7 candidates x 3 seeds = 21 tasks).
source systems/B1_encoder_cls/slurm/common.sh
export HF_HUB_OFFLINE=1
MODE="${MODE:-cv4}"
EXTRA="${EXTRA:-}"
i=${SLURM_ARRAY_TASK_ID}
read -r MODEL SIZE <<< "${CANDIDATES[$((i / 3))]}"
SEED=${SEEDS[$((i % 3))]}
"${PY}" systems/B1_encoder_cls/train.py --model "${MODEL}" --size "${SIZE}" --mode "${MODE}" --seed "${SEED}" ${EXTRA}
