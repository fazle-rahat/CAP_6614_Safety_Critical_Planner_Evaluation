#!/bin/bash
# Score AutoVLA generations: to_replay.py (shards -> replay npz), then navtest_dump.sbatch's path with AGENT=replay.
# Env: GLOB (generation shards, in results/autovla), EXP, SPLIT [navtest]
#SBATCH --job-name=xp_avla_score
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-score-%j.out
set -euo pipefail
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
X=$XP_ROOT; P=$NAVSIM_ROOT
cd $X/results/autovla
python $X/scripts/autovla/to_replay.py --glob "$GLOB" --out $X/results/autovla/replay_$EXP.npz
export AGENT=replay TOPK=0 REPLAY=$X/results/autovla/replay_$EXP.npz EXP SPLIT=${SPLIT:-navtest}
bash $X/scripts/navtest_dump.sbatch
