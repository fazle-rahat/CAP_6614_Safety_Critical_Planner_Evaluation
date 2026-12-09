#!/bin/bash
# v2 criticality features for all navtest scenes (CPU only). Submit: sbatch scripts/criticality_v2_features.sbatch
#SBATCH --job-name=crit_v2
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-crit-v2-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT
echo "node $(hostname) start $(date)"
/usr/bin/time -v python -u scripts/criticality_v2_features.py --out data/criticality/navtest_features_v2.csv --workers 32 2>&1 | grep -v RuntimeWarning
echo "end $(date)"
