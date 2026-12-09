#!/bin/bash
# AutoVLA port check: vLLM greedy + 4 samples on 10 navtest scenes, then the transformers reference path on the same scenes.
#SBATCH --job-name=xp_avla_check
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1    # envs/vllm is torch cu130: no V100 (sm_70) kernels
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-check-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
X=$XP_ROOT; P=$NAVSIM_ROOT; A=$X/assets/autovla
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export CUDA_HOME=$VLLM_ENV/lib/python3.12/site-packages/nvidia/cu13 PATH=$VLLM_ENV/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
export PYTHONPATH=${VLLM_EXTRA_PYTHONPATH:-}   # the vLLM env is separate from the devkit env
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_LOGGING_LEVEL=DEBUG PYTHONFAULTHANDLER=1   # in-process engine so stack dumps show it
PY=$VLLM_ENV/bin/python source $REPO_ROOT/navsim_tools/gpu_guard.sh    # guard tests torch with $PY
PY=$VLLM_ENV/bin/python; R=$X/results/autovla; rm -f $R/gen_check.jsonl
echo "node $(hostname) start $(date)"
$PY -u $X/scripts/autovla/generate.py --inputs $R/inputs_navtest.jsonl --model $A/autovla_hf --codebook $A/agent_vocab.pkl \
  --out $R/gen_check.jsonl --n 4 --limit 10 --chunk 10 ${EAGER:+--eager}
$PY -u $X/scripts/autovla/hf_check.py --inputs $R/inputs_navtest.jsonl --model $A/autovla_hf --codebook $A/agent_vocab.pkl \
  --vllm $R/gen_check.jsonl --limit 10
echo "end $(date)"
