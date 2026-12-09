#!/bin/bash
# Logged human trajectory (NAVSIM's human_agent) scored on all 12,146 navtest scenes with the same scorer and
# metric cache as the planners. It is the "Human" reference row of every navtest table. CPU only.
# Output: $XP_ROOT/results/human_navtest/<timestamp>.csv
#SBATCH --job-name=human_navtest
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/human_navtest-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd "$NAVSIM_DEVKIT_ROOT"
CACHE=${CACHE:-$NAVSIM_EXP_ROOT/Drive-JEPA-cache/metric_cache}
python -u $REPO_ROOT/navsim_tools/run_pdm_score_nonmodule_agent.py \
  train_test_split=navtest agent=human_agent \
  worker=single_machine_thread_pool worker.max_workers=${MAX_WORKERS:-14} worker.use_process_pool=true \
  metric_cache_path=$CACHE output_dir=$XP_ROOT/results/human_navtest experiment_name=human_navtest
python $REPO_ROOT/navsim_tools/summarize_pdms.py "$(ls -t $XP_ROOT/results/human_navtest/*.csv | head -1)"
