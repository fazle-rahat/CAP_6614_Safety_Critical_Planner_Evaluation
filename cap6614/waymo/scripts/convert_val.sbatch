#!/bin/bash
#SBATCH --job-name=waymo-conv
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-7
#SBATCH --output=logs/convert-%A_%a.out
# Streaming conversion of Waymo Perception v1.4.3 validation: download one segment,
# convert to NAVSIM layout (waymo_to_navsim.py), delete the raw file. Resumable.
set -u
source "${REPO_ROOT:?source env.sh in the repository root before sbatch}/env.sh"
W=$CAP_ROOT/waymo
OUT=$W/data/perception_val
STAGE=$W/data/_staging/task_${SLURM_ARRAY_TASK_ID}
G=${GCLOUD:-gcloud}   # Google Cloud CLI, authenticated with an account that accepted the Waymo licence
NT=${SLURM_ARRAY_TASK_COUNT:-8}
cd $W/scripts
mkdir -p $STAGE $OUT/meta
LIST=$W/data/val_segments.txt
i=0
while read -r URL; do
  if (( i % NT == SLURM_ARRAY_TASK_ID )); then
    B=$(basename "$URL"); SEG=${B#segment-}; SEG=${SEG%_with_camera_labels.tfrecord}
    if [ -f "$OUT/meta/$SEG.json" ]; then echo "skip $SEG"; else
      echo "[$(date +%T)] $SEG"
      $G storage cp "$URL" "$STAGE/" -q && python waymo_to_navsim.py "$STAGE/$B" --out $OUT --split waymo_val > /dev/null \
        && echo "  ok" || echo "  FAILED $SEG" | tee -a $W/logs/failed.txt
      rm -f "$STAGE/$B"
    fi
  fi
  i=$((i+1))
done < $LIST
rmdir $STAGE 2>/dev/null
echo done
