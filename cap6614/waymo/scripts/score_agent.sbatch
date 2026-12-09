#!/bin/bash
#SBATCH --job-name=waymo-score
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/score-%x-%j.out
# Score an agent on Waymo with NAVSIM's unchanged PDM scorer. Env: AGENT (hydra agent name), EXP, EXTRA (overrides).
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
W=$CAP_ROOT/waymo
export OPENSCENE_DATA_ROOT=$W/data/perception_val
cd "$NAVSIM_DEVKIT_ROOT"
echo "node $(hostname) job ${SLURM_JOB_ID} start $(date)"
python -u $W/scripts/run_pdm_score_waymo.py train_test_split=waymo_val agent=${AGENT} \
  worker=single_machine_thread_pool worker.max_workers=${WORKERS:-14} worker.use_process_pool=true \
  metric_cache_path=$W/data/metric_cache_waymo_val output_dir=$W/results/${EXP} experiment_name=${EXP} ${EXTRA:-} 2>&1 | grep -v Warning | tail -20
python $REPO_ROOT/navsim_tools/summarize_pdms.py "$(ls -t $W/results/${EXP}/*.csv | head -1)" | head -12
echo "end $(date)"
