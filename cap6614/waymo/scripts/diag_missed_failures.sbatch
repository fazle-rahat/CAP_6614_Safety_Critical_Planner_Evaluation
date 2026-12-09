#!/bin/bash
#SBATCH -J wy_missed
#SBATCH -p normal
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/missed-%j.out
set -e
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/waymo/scripts
DIAG_DATASET=${DIAG_DATASET:-waymo} python diag_missed_failures.py --workers 16
