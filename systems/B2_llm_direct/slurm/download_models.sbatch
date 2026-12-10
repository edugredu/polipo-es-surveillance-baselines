#!/bin/bash
#SBATCH --job-name=polipo_b2_download
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=systems/B2_llm_direct/logs/download_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/download_%j.err
# Downloads B2 candidate LLMs (weights, config, tokenizer, chat template) into varadero's scratch.
# MODELS can be overridden (space-separated) to fetch a subset.
source systems/B2_llm_direct/slurm/common.sh
MODELS="${MODELS:-Qwen/Qwen3.6-27B google/gemma-4-31B-it openai/gpt-oss-120b BSC-LT/ALIA-40b-instruct-2606 meta-llama/Llama-3.3-70B-Instruct google/medgemma-27b-text-it}"
"${PY}" - ${MODELS} <<'PY'
import sys
from huggingface_hub import snapshot_download
allow = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "LICENSE*", "README.md", "*.tiktoken"]
for m in sys.argv[1:]:
    try:
        p = snapshot_download(m, allow_patterns=allow, ignore_patterns=["original/*", "metal/*", "*.gguf", "*.pth", "consolidated*"])
        print("ok", m, p, flush=True)
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:200], flush=True)
PY
du -sh "${HF_HUB_CACHE}"/models--* 2>/dev/null
