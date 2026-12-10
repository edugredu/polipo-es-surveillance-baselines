# Shared settings for B1 jobs (sourced). No report text is printed by the jobs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/gplsi/egrande/polipos}"
VENV="${VENV:-.venv-a3-a4-dgx}"
PY="${VENV}/bin/python"
[ -x "${PY}" ] || { echo "Missing ${VENV}; run preannotation/slurm/bootstrap_a3_a4_env.sbatch" >&2; exit 1; }
# Hugging Face cache on the compute-node scratch. /scratch is a LOCAL disk of each node (not shared,
# not visible from the login node): B1 jobs are pinned to allen.iuii.ua.es, where the models are.
if [ -z "${SCRATCH_ROOT:-}" ]; then
  for d in /scratch/egrande /scratch/gplsi/egrande; do
    if [ -d "$d" ] && [ -w "$d" ]; then SCRATCH_ROOT="$d"; break; fi
  done
fi
[ -n "${SCRATCH_ROOT:-}" ] || { echo "No writable scratch directory found (tried /scratch/gplsi/egrande, /scratch/egrande)" >&2; ls -ld /scratch /scratch/* 2>&1 | head >&2; exit 1; }
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_HUB_CACHE}"
echo "scratch=${SCRATCH_ROOT} HF_HOME=${HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-none}"
"${PY}" -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'transformers',transformers.__version__)"
# Candidate set, pre-registered in systems/B1_encoder_cls/README.md: "model size"
CANDIDATES=(
  "PlanTL-GOB-ES/roberta-base-biomedical-clinical-es base"
  "PlanTL-GOB-ES/bsc-bio-ehr-es base"
  "IIC/RigoBERTa-Clinical large"
  "llange/xlm-roberta-large-spanish-clinical large"
  "IIC/RigoBERTa-2.0 large"
  "FacebookAI/xlm-roberta-large large"
  "tfidf_lr base"
)
SEEDS=(13 42 2026)
