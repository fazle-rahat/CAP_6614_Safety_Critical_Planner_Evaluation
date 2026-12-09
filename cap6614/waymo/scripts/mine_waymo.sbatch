#!/bin/bash
#SBATCH --job-name=waymo-mine
#SBATCH --partition=normal
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/mine-%j.out
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
W=$CAP_ROOT/waymo
cd $W/scripts && time python mine_waymo.py --workers 16 && cd $W && \
python ../scripts/criticality_v2_tiers.py --features data/criticality/waymo_val_features_v2.csv \
  --labels-out data/criticality/waymo_val_tiers_v2_check.csv --grid-out results/waymo_v2_grid_counts.csv
