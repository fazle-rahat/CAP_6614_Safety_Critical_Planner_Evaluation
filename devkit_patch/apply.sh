#!/bin/bash
# Prepare the Drive-JEPA NAVSIM v1.1 devkit for this study. Run once, after "source env.sh".
#  1. drive_jepa_msda_pytorch.patch: lets DRIVE_JEPA_MSDA_PYTORCH=1 replace mmcv 1.7.2's prebuilt multi-scale
#     deformable-attention CUDA kernel, which silently returns zeros on H100 (sm_90), by mmcv's PyTorch version.
#     Without it Drive-JEPA scores about 56 PDMS on navtest on H100 instead of 93.7.
#  2. config/: Hydra agent configs for WoTE, DiffusionDrive and the replay agent (AutoVLA), and two extra navtest
#     splits: navtest_critical (295 scenes, the earlier criticality set used for the all-256-candidate WoTE check)
#     and navtest_sub2k (random 2,000-scene subset for the WoTE all-256 run). The waymo_val split is written by
#     cap6614/waymo/scripts/metric_cache.sbatch.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEVKIT=${NAVSIM_DEVKIT_ROOT:?source env.sh first}
cd "$DEVKIT/.."
if git apply --check "$HERE/drive_jepa_msda_pytorch.patch" 2>/dev/null; then
  git apply "$HERE/drive_jepa_msda_pytorch.patch" && echo "applied MSDA patch"
else
  echo "MSDA patch already applied (or the file differs): check navsim/agents/drive_jepa_perception_based/bevformer/multi_scale_deformable_attn_function.py"
fi
cp -rv "$HERE/config/." "$DEVKIT/navsim/planning/script/config/common/"
