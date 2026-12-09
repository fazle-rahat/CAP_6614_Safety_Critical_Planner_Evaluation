#!/bin/bash
# AutoVLA generation with vLLM (generate.py) -- one shard per array task.
# Env vars (shell env):  SPLIT [navtest]  N samples [20]  NSHARDS [= array size]  TOKENS subset file []  LIMIT []  TAG []
# Submit:  N=20 sbatch --array=0-7 gen.sbatch   (from the repository root)
#SBATCH --job-name=xp_avla_gen
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1    # envs/vllm is torch cu130: no V100 (sm_70) kernels
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-gen-%A_%a.out

set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
X=$XP_ROOT
P=$NAVSIM_ROOT
A=$X/assets/autovla
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export CUDA_HOME=$VLLM_ENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONPATH=${VLLM_EXTRA_PYTHONPATH:-}   # the vLLM env is separate from the devkit env
# vLLM's separate EngineCore process hangs at startup on this cluster (after "Using V2 Model Runner");
# running the engine in-process works (check job 867469)
export VLLM_ENABLE_V1_MULTIPROCESSING=0
PY=$VLLM_ENV/bin/python source $REPO_ROOT/navsim_tools/gpu_guard.sh    # guard tests torch with $PY

SPLIT=${SPLIT:-navtest}; N=${N:-20}; TAG=${TAG:-}
SHARD=${SLURM_ARRAY_TASK_ID:-0}; NSHARDS=${NSHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
OUT=$X/results/autovla/gen_${SPLIT}${TAG}.s${SHARD}of${NSHARDS}.jsonl
echo "node: $(hostname)  job: ${SLURM_JOB_ID:-local}  shard $SHARD/$NSHARDS  n=$N  out=$OUT  start: $(date)"
$VLLM_ENV/bin/python -u $X/scripts/autovla/generate.py \
  --inputs $X/results/autovla/inputs_${SPLIT}.jsonl --model $A/autovla_hf --codebook $A/agent_vocab.pkl \
  --out $OUT --n $N --shard $SHARD --nshards $NSHARDS ${TOKENS:+--tokens $TOKENS} ${LIMIT:+--limit $LIMIT} ${EAGER:+--eager}
echo "end: $(date)"
