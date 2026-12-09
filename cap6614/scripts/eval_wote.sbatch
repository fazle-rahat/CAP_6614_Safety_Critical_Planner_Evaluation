#!/bin/bash
# WoTE (released ckpt) scored by the Drive-JEPA NAVSIM v1.1 devkit -- same scorer and metric cache as Drive-JEPA.
# Used for the all-256-candidate WoTE check on the navtest_critical split (paper Section 7, proposal_metrics.py).
# Env vars (pass through the shell env, not --export, which splits on commas):
#   EXP     experiment name (results/$EXP)                       [wote_navtest_critical]
#   SPLIT   train_test_split config                              [navtest_critical]
#   CACHE   metric cache dir                                     [$NAVSIM_EXP_ROOT/Drive-JEPA-cache/metric_cache]
#   DUMP    1 = dump + score all 256 candidates (attribution)    [1]
#   EXTRA   extra hydra overrides                                []
# Submit:  EXP=... sbatch [--exclude=<bad nodes>] eval_wote.sbatch
#SBATCH --job-name=wote_eval
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-wote-%j.out

set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
C=$CAP_ROOT
P=$NAVSIM_ROOT
export PYTHONPATH=$C:$PYTHONPATH          # wote_pkg
cd "$NAVSIM_DEVKIT_ROOT"
EXP=${EXP:-wote_navtest_critical}; SPLIT=${SPLIT:-navtest_critical}
CACHE=${CACHE:-$NAVSIM_EXP_ROOT/Drive-JEPA-cache/metric_cache}; DUMP=${DUMP:-1}
echo "node: $(hostname)  job: ${SLURM_JOB_ID:-local}  exp: $EXP  split: $SPLIT  dump: $DUMP  start: $(date)"
source $REPO_ROOT/navsim_tools/gpu_guard.sh

SCRIPT=navsim/planning/script/run_pdm_score.py
if [ "$DUMP" = 1 ]; then
  SCRIPT=$C/scripts/dump_proposals_driver_wote.py
  export PROP_OUT=$C/results/$EXP/proposals; rm -rf "$PROP_OUT"
fi
RUNLOG=$C/results/$EXP.log
python -u $SCRIPT \
  train_test_split=$SPLIT agent=wote_agent \
  agent.checkpoint_path="'$WOTE_ASSETS/epoch=29-step=19950.ckpt'" \
  worker=single_machine_thread_pool worker.max_workers=${MAX_WORKERS:-8} worker.use_process_pool=true \
  metric_cache_path=$CACHE output_dir=$C/results/$EXP experiment_name=$EXP ${EXTRA:-} 2>&1 | tee $RUNLOG

echo "agent failures: $(grep -c 'Agent failed for token' $RUNLOG || true)"
csv=$(ls -t $(find $C/results/$EXP -maxdepth 1 -name "*.csv") | head -1)
echo "results: $csv"
python $REPO_ROOT/navsim_tools/summarize_pdms.py "$csv"
echo "end: $(date)"
