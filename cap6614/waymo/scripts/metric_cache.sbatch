#!/bin/bash
#SBATCH --job-name=waymo-mc
#SBATCH --partition=normal
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/metric_cache-%j.out
# Build the NAVSIM metric cache for the converted Waymo scenes (waymo_metric_cache.py), then register the
# waymo_val split (scene filter written by waymo_metric_cache.py) in the devkit config.
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
W=$CAP_ROOT/waymo
cd $W/scripts && time python -W ignore waymo_metric_cache.py --out $W/data/metric_cache_waymo_val --workers 16
# register the split in the devkit config (same practice as navtest_critical)
CFG=$NAVSIM_DEVKIT_ROOT/navsim/planning/script/config/common/train_test_split
cp $W/data/criticality/waymo_val_scene_filter.yaml $CFG/scene_filter/waymo_val.yaml
printf "defaults:\n  - scene_filter: waymo_val\n\ndata_split: waymo_val\n" > $CFG/waymo_val.yaml
