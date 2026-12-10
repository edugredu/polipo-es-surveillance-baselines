#!/bin/bash
#SBATCH --job-name=polipo_b1_final
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=systems/B1_encoder_cls/logs/final_%j.out
#SBATCH --error=systems/B1_encoder_cls/logs/final_%j.err
# B1 frozen system (TF-IDF + logistic regression, selected in CV) trained on all 594 development
# cases and applied to the test split. CPU only. Predictions are not scored here.
source systems/B1_encoder_cls/slurm/common.sh
for SEED in 13 42 2026; do
  "${PY}" systems/B1_encoder_cls/train.py --model tfidf_lr --mode final --final --seed "${SEED}"
done
