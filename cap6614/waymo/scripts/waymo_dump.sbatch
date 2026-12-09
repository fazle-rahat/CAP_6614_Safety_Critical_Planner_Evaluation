#!/bin/bash
# Waymo version of Cross_paradigm/scripts/navtest_dump.sbatch: official PDMS for one agent + dump/score of all its
# candidates, on the converted Waymo Perception val scenes, with NAVSIM's unchanged scorer and the Waymo metric cache.
# Env: AGENT drivejepa|wote|diffusiondrive|replay (REPLAY=path for replay), TOPK [0 = all], EXP, MAX_WORKERS
#SBATCH --job-name=wy_dump
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/dump-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
X=$XP_ROOT
C=$CAP_ROOT
W=$C/waymo
P=$NAVSIM_ROOT
export PYTHONPATH=$C:$X/pkgs:$PYTHONPATH
export OPENSCENE_DATA_ROOT=$W/data/perception_val
cd "$NAVSIM_DEVKIT_ROOT"
AGENT=${AGENT:?set AGENT}; export AGENT
export TOPK=${TOPK:-0}
EXP=${EXP:-${AGENT}_waymo_val}
echo "node: $(hostname)  job: ${SLURM_JOB_ID:-local}  agent: $AGENT  topk: $TOPK  start: $(date)"
source $REPO_ROOT/navsim_tools/gpu_guard.sh
case $AGENT in
  drivejepa)
    [ "${DRIVE_JEPA_MSDA_PYTORCH:-0}" = 1 ] || { echo "MSDA fix not set -- aborting"; exit 1; }
    export WAYMO_PLACEHOLDER_CAMS=cam_b0
    AGENT_ARGS="agent=drive_jepa_perception_based_agent agent.config.latent=False
      agent.checkpoint_path=$NAVSIM_EXP_ROOT/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl.ckpt" ;;
  wote)
    AGENT_ARGS="agent=wote_agent agent.checkpoint_path='$WOTE_ASSETS/epoch=29-step=19950.ckpt'" ;;
  replay)
    AGENT_ARGS="agent=replay_agent agent.replay_path=${REPLAY:?set REPLAY}" ;;
  diffusiondrive)
    AGENT_ARGS="agent=diffusiondrive_agent agent.checkpoint_path=$X/assets/diffusiondrive/diffusiondrive_navsim_88p1_PDMS.ckpt" ;;
esac
export PROP_OUT=$W/results/$EXP/proposals; rm -rf "$PROP_OUT"
RUNLOG=$W/results/$EXP.log
python -u $W/scripts/dump_driver_waymo.py \
  train_test_split=waymo_val $AGENT_ARGS \
  worker=single_machine_thread_pool worker.max_workers=${MAX_WORKERS:-12} worker.use_process_pool=true \
  metric_cache_path=$W/data/metric_cache_waymo_val output_dir=$W/results/$EXP experiment_name=$EXP ${EXTRA:-} 2>&1 | grep -v Warning | tee $RUNLOG
echo "agent failures: $(grep -c 'Agent failed for token' $RUNLOG || true)"
csv=$(ls -t $(find $W/results/$EXP -maxdepth 1 -name "*.csv") | head -1)
echo "results: $csv"
python $REPO_ROOT/navsim_tools/summarize_pdms.py "$csv"
echo "dumped scenes: $(cat $PROP_OUT/*.jsonl | wc -l)"
echo "end: $(date)"
