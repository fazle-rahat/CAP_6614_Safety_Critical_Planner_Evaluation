#!/bin/bash
#SBATCH -J tier_eval_waymo
#SBATCH -p normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o logs/tier_eval_waymo-%j.out
# Matched-control evaluation of the frozen tiers on Waymo (CPU only), written to waymo/results/matched/:
#   waymo_hf              human-feasible universe (5,255 scenes): Tables W2-W4, Figure W5
#   waymo_hf_speed        same, restricted to ego speed 0.3-20 m/s (declared secondary analysis)
#   waymo_navsim_curated  all scenes kept by NAVSIM's own split curation (post-hoc check, Section 6.5)
# Needs: waymo/data/criticality/{waymo_val_tiers_v2,waymo_val_human_feasible,waymo_val_navsim_curated,waymo_val_context}.csv,
#        planner result CSVs in waymo/results/<exp>/ and candidate dumps in waymo/dumps/.
set -e
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
cd $CAP_ROOT/scripts
T=../waymo/data/criticality/waymo_val_tiers_v2.csv
WR=$CAP_ROOT/waymo/results/matched
python tier_eval.py --dataset waymo --tiers $T --out $WR/waymo_hf > /dev/null
python tier_eval.py --dataset waymo --tiers $T --speed 0.3 20 --out $WR/waymo_hf_speed > /dev/null
python tier_eval.py --dataset waymo --tiers $T --all-scenes --universe ../waymo/data/criticality/waymo_val_navsim_curated.csv \
  --out $WR/waymo_navsim_curated > /dev/null
echo done
