# Shared settings for B2 jobs (sourced). All B2 runs use the same server: the DGX partition (allen,
# lovelace; 8 x A100 40 GB each; driver 580), one vLLM build (VENV, default .venv-qwen-vllm-varadero:
# vLLM 0.22.1, torch 2.11 + CUDA 13, if it runs on the DGX) and bf16 weights (gpt-oss: native MXFP4).
# /scratch is local to each node: models are downloaded on both. No report text is printed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/gplsi/egrande/polipos}"
VENV="${VENV:-.venv-qwen-vllm-varadero}"
export PATH="${PWD}/${VENV}/bin:${PATH}"
PY="${VENV}/bin/python"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/egrande}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"   # token stays in home, never printed
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${SCRATCH_ROOT}/vllm}"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH_ROOT}/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SCRATCH_ROOT}/cache}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${SCRATCH_ROOT}/flashinfer}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${SCRATCH_ROOT}/torch_extensions}"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# No nvcc on the DGX nodes: avoid FlashInfer JIT-compiled sampling kernels (as the varadero jobs do).
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "${HF_HUB_CACHE}" "${VLLM_CACHE_ROOT}" "${TORCH_HOME}" "${XDG_CACHE_HOME}" "${FLASHINFER_WORKSPACE_BASE}" "${TORCH_EXTENSIONS_DIR}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-none} HF_HOME=${HF_HOME}"
# Tensor-parallel size per model on A100 40 GB (bf16 weights + KV cache at gpu_memory_utilization 0.88).
declare -A TP_OF=(
  ["Qwen/Qwen3.6-27B"]=4
  ["google/medgemma-27b-text-it"]=2
  ["google/gemma-4-31B-it"]=4
  ["openai/gpt-oss-120b"]=4
  ["BSC-LT/ALIA-40b-instruct-2606"]=4
  ["meta-llama/Llama-3.3-70B-Instruct"]=8
)
