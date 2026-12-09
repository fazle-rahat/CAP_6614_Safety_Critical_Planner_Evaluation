#!/bin/bash
#SBATCH -J paper_waymo
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/paper_waymo-%j.out
# Waymo results section: analysis tables (waymo/results/paper_v2/*.csv) and the rule-based qualitative renders
# (waymo/results/paper_v2/qualitative/, Figures W9-W20). CPU only.
set -e
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/waymo/scripts
P=$CAP_ROOT/waymo/results/paper_v2
python paper_waymo_results.py --out $P
python waymo_qualitative_audit.py --workers 8 --paper-dir $P
echo done
