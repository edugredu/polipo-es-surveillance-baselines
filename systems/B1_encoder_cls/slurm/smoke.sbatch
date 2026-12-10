#!/bin/bash
#SBATCH --job-name=polipo_b1_smoke
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=systems/B1_encoder_cls/logs/smoke_%j.out
#SBATCH --error=systems/B1_encoder_cls/logs/smoke_%j.err
# Smoke test: one base model and TF-IDF, CV fold 0 of folds 0-3, one seed. Never touches fold 4 or test.
source systems/B1_encoder_cls/slurm/common.sh
export HF_HUB_OFFLINE=1
OUT=systems/B1_encoder_cls/predictions_smoke
"${PY}" systems/B1_encoder_cls/train.py --model PlanTL-GOB-ES/roberta-base-biomedical-clinical-es --size base --mode cv4 --seed 13 --only-task fold0 --out-dir "${OUT}"
"${PY}" systems/B1_encoder_cls/train.py --model tfidf_lr --mode cv4 --seed 13 --only-task fold0 --out-dir "${OUT}"
