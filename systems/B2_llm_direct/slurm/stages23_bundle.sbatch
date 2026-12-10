#!/bin/bash
#SBATCH --job-name=polipo_b2_s23
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --output=systems/B2_llm_direct/logs/s23bundle_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/s23bundle_%j.err
# Stages 2 and 3 (and B2 test predictions) for the models that need 4 GPUs, run sequentially in one allocation so the
# GPUs are held until all runs finish. Configurations from predictions/STAGE1_SELECTION.txt
# (pre-registered selection). Llama-3.3-70B (8 GPUs) and MedGemma (2 GPUs) run in their own jobs. A failed step is
# logged and the next one continues.
source systems/B2_llm_direct/slurm/common.sh
export HF_HUB_OFFLINE=1
run() { echo "== $(date +%H:%M:%S) $*"; "${PY}" systems/B2_llm_direct/run.py "$@" || echo "FAILED: $*"; }
G=google/gemma-4-31B-it
# stage 2: selected configuration, k = 5, formats A and B, folds 0-3
run --model $G --tp 4 --prompt steps --thinking off --samples 5 --cases dev
run --model $G --tp 4 --prompt steps --thinking off --samples 5 --cases dev --format B
# stage 3: selected configuration, k = 5, evaluation fold with typo perturbations
run --model $G --tp 4 --prompt steps --thinking off --samples 5 --cases holdout --robustness
# test split: predictions of the frozen B2 system (selected configuration, k = 5, format A). Not scored here:
# scoring happens once for all systems with systems/final_eval/score.sh.
run --model $G --tp 4 --prompt steps --thinking off --samples 5 --cases test --final
# stage 3 (descriptive): each model's best stage-1 configuration, k = 1, evaluation fold
run --model $G --tp 4 --prompt steps --thinking off --samples 1 --cases holdout
run --model Qwen/Qwen3.6-27B --tp 4 --prompt direct --thinking on --samples 1 --cases holdout
run --model openai/gpt-oss-120b --tp 4 --prompt direct --thinking on --samples 1 --cases holdout
run --model BSC-LT/ALIA-40b-instruct-2606 --tp 4 --prompt direct --thinking na --samples 1 --cases holdout
echo "== $(date +%H:%M:%S) bundle done"
