#!/bin/bash
#SBATCH -J wqual
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o logs/qual-%j.out
set -e
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/waymo/scripts
python waymo_qualitative_audit.py --workers 8
