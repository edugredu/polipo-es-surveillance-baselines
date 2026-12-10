#!/bin/bash
#SBATCH --job-name=polipo_b2_envcheck
#SBATCH --partition=dgx
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=systems/B2_llm_direct/logs/envcheck_%j.out
#SBATCH --error=systems/B2_llm_direct/logs/envcheck_%j.err
source systems/B2_llm_direct/slurm/common.sh
"${PY}" -c "import torch,vllm,platform;print('python',platform.python_version(),'vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available(),'device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); x=torch.randn(1024,1024,device='cuda'); print('matmul ok', float((x@x).sum())!=0)"
