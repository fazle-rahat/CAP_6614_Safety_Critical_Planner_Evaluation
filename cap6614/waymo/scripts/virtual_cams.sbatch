#!/bin/bash
#SBATCH --job-name=waymo-vcam
#SBATCH --partition=normal
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --array=0-15
#SBATCH --output=logs/vcam-%A_%a.out
# Render virtual nuPlan CAM_F0/L0/R0 for all converted Waymo logs (virtual_cams.py), 13 logs per task.
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/waymo/scripts
A=$((SLURM_ARRAY_TASK_ID*13)); B=$((A+13))
python virtual_cams.py --logs-from $A --logs-to $B
