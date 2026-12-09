# Source this file from the repository root before running any script or submitting any job:
#     source env.sh
# Edit the four "set these" lines (or export the variables before sourcing) to match your machine.

# --- set these ------------------------------------------------------------------------------------------------
# Data + experiment root: holds dataset/ (OpenScene navsim_logs, sensor_blobs, nuPlan maps) and exp/ (metric cache,
# Drive-JEPA checkpoint). See README.md, "Data preparation".
export NAVSIM_ROOT=${NAVSIM_ROOT:-$HOME/navsim_workspace}
# The navsim_v1 folder of a Drive-JEPA clone (https://github.com/linhanwang/Drive-JEPA, commit e21f474).
export NAVSIM_DEVKIT_ROOT=${NAVSIM_DEVKIT_ROOT:-$NAVSIM_ROOT/Drive-JEPA/navsim_v1}
# Python environment with requirements/drive-jepa-env.txt (its bin/ is put first on PATH).
export DRIVE_JEPA_ENV=${DRIVE_JEPA_ENV:-$NAVSIM_ROOT/envs/drive-jepa}
# Separate Python environment with requirements/vllm-env.txt (AutoVLA generation only).
export VLLM_ENV=${VLLM_ENV:-$NAVSIM_ROOT/envs/vllm}
# --------------------------------------------------------------------------------------------------------------

export REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CAP_ROOT=$REPO_ROOT/cap6614                 # scene miner, tier evaluation, Waymo pipeline, figures
export XP_ROOT=$REPO_ROOT/cross_paradigm           # planner dumps, attribution and matched-control analyses
export WOTE_ASSETS=${WOTE_ASSETS:-$CAP_ROOT/WoTE_assets}

# NAVSIM / nuPlan devkit variables (names fixed by the devkit)
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT=$NAVSIM_ROOT/dataset/maps
export OPENSCENE_DATA_ROOT=$NAVSIM_ROOT/dataset
export NAVSIM_EXP_ROOT=$NAVSIM_ROOT/exp

# Drive-JEPA vendors vjepa2 inside navsim_v1; wote_pkg lives in cap6614/, dd_pkg and replay_pkg in cross_paradigm/pkgs.
export PYTHONPATH=$NAVSIM_DEVKIT_ROOT:$CAP_ROOT:$XP_ROOT/pkgs
[ -d "$DRIVE_JEPA_ENV/bin" ] && export PATH=$DRIVE_JEPA_ENV/bin:$PATH

# mmcv 1.7.2's prebuilt deformable-attention CUDA kernel silently returns zeros on H100 (sm_90); with the devkit patch
# (devkit_patch/apply.sh) this switch uses mmcv's pure-PyTorch implementation instead.
export DRIVE_JEPA_MSDA_PYTORCH=1

mkdir -p "$REPO_ROOT/logs"
