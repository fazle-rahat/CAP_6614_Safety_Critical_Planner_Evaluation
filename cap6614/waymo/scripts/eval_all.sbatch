#!/bin/bash
#SBATCH -J wy_eval
#SBATCH -p normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o logs/eval-%j.out
# Full Waymo evaluation: proposal/selection decomposition (Cross_paradigm analyze.py, unchanged) and the
# critical-set analyses (waymo_eval.py) on the human-feasible universe and on all scenes.
set -e
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
W=$CAP_ROOT/waymo
cd $W
python $XP_ROOT/scripts/analyze.py dumps/drivejepa_waymo_val.npz dumps/wote_waymo_val.npz \
  dumps/diffusiondrive_waymo_val.npz --B 2000 --out $W/results/summary_waymo_val.csv
python scripts/waymo_eval.py --B 2000 --out $W/results/eval
python scripts/waymo_eval.py --B 2000 --all-scenes --out $W/results/eval_all_scenes
echo done
