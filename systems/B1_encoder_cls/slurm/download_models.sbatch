#!/bin/bash
#SBATCH --job-name=polipo_b1_download
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=systems/B1_encoder_cls/logs/download_%j.out
#SBATCH --error=systems/B1_encoder_cls/logs/download_%j.err
# Downloads the B1 candidate encoders into the default Hugging Face cache (weights, config, tokenizer only).
source systems/B1_encoder_cls/slurm/common.sh
"${PY}" - <<'PY'
from huggingface_hub import snapshot_download
models = ["PlanTL-GOB-ES/roberta-base-biomedical-clinical-es", "PlanTL-GOB-ES/bsc-bio-ehr-es", "IIC/RigoBERTa-Clinical",
          "llange/xlm-roberta-large-spanish-clinical", "IIC/RigoBERTa-2.0", "FacebookAI/xlm-roberta-large"]
allow = ["*.json", "*.safetensors", "*.model", "*.txt", "pytorch_model.bin", "LICENSE", "README.md"]
for m in models:
    p = snapshot_download(m, allow_patterns=allow, ignore_patterns=["optimizer.pt", "rng_state.pth", "*.onnx", "*.msgpack", "*.h5", "*.ot"])
    print("ok", m, p)
PY
