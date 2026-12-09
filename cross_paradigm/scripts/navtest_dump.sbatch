#!/bin/bash
# Cross-paradigm study: official navtest PDMS for one agent + dump/score of its proposals (dump_driver.py).
# All agents run in the Drive-JEPA NAVSIM v1.1 devkit with the same scorer and metric cache.
# Env vars (pass through the shell env, not --export, which splits on commas):
#   AGENT   drivejepa | wote | diffusiondrive                                  (required)
#   TOPK    own-top candidates to simulator-score, 0 = all      [32]
#   SPLIT   train_test_split                                   [navtest]
#   CACHE   metric cache dir                                   [Drive-JEPA-cache/metric_cache]
# Submit:  AGENT=wote sbatch [--exclude=<bad nodes>] navtest_dump.sbatch
#SBATCH --job-name=xp_dump
#SBATCH --partition=normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-dump-%j.out

set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
X=$XP_ROOT
C=$CAP_ROOT
P=$NAVSIM_ROOT
export PYTHONPATH=$C:$X/pkgs:$PYTHONPATH   # wote_pkg, dd_pkg, replay_pkg
cd "$NAVSIM_DEVKIT_ROOT"                  # Drive-JEPA loads ./data/8192.npy and ./vjepa2 configs relatively
AGENT=${AGENT:?set AGENT}; export AGENT
export TOPK=${TOPK:-32}
SPLIT=${SPLIT:-navtest}; CACHE=${CACHE:-$NAVSIM_EXP_ROOT/Drive-JEPA-cache/metric_cache}
EXP=${EXP:-${AGENT}_${SPLIT}}
echo "node: $(hostname)  job: ${SLURM_JOB_ID:-local}  agent: $AGENT  split: $SPLIT  topk: $TOPK  start: $(date)"
source $REPO_ROOT/navsim_tools/gpu_guard.sh

case $AGENT in
  drivejepa)
    [ "${DRIVE_JEPA_MSDA_PYTORCH:-0}" = 1 ] || { echo "MSDA fix not set -- aborting"; exit 1; }
    AGENT_ARGS="agent=drive_jepa_perception_based_agent agent.config.latent=False
      agent.checkpoint_path=$NAVSIM_EXP_ROOT/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl.ckpt" ;;
  wote)
    AGENT_ARGS="agent=wote_agent agent.checkpoint_path='$WOTE_ASSETS/epoch=29-step=19950.ckpt'" ;;
  replay)
    AGENT_ARGS="agent=replay_agent agent.replay_path=${REPLAY:?set REPLAY}" ;;
  diffusiondrive)
    AGENT_ARGS="agent=diffusiondrive_agent agent.checkpoint_path=$X/assets/diffusiondrive/diffusiondrive_navsim_88p1_PDMS.ckpt" ;;
esac

export PROP_OUT=$X/results/$EXP/proposals; rm -rf "$PROP_OUT"
RUNLOG=$X/results/$EXP.log
python -u $X/scripts/dump_driver.py \
  train_test_split=$SPLIT $AGENT_ARGS \
  worker=single_machine_thread_pool worker.max_workers=${MAX_WORKERS:-12} worker.use_process_pool=true \
  metric_cache_path=$CACHE output_dir=$X/results/$EXP experiment_name=$EXP 2>&1 | tee $RUNLOG

grep -q "no kernel image" $RUNLOG && echo "!!! 'no kernel image' errors -- this PDMS is NOT valid !!!"
echo "agent failures: $(grep -c 'Agent failed for token' $RUNLOG || true)"
csv=$(ls -t $(find $X/results/$EXP -maxdepth 1 -name "*.csv") | head -1)
echo "results: $csv"
python $REPO_ROOT/navsim_tools/summarize_pdms.py "$csv"
echo "dumped scenes: $(cat $PROP_OUT/*.jsonl | wc -l)"
echo "end: $(date)"
