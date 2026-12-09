#!/bin/bash
#SBATCH --job-name=qual_audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-qual-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/scripts
python -u -W ignore qualitative_audit.py --workers 8
