"""DiffusionDrive (github.com/hustvl/DiffusionDrive @ 9b52ed0, navsim/agents/diffusiondrive; MIT licence, see LICENSE)
re-homed so it runs inside the Drive-JEPA NAVSIM v1.1 devkit with the same scorer and metric cache as the other planners.
Changes vs upstream: import paths (navsim.agents.diffusiondrive -> dd_pkg.diffusiondrive); the sensor config requests
only CAM_L0/F0/R0 + LiDAR of the current frame (the only inputs its feature builder reads); the model's test-time
forward also returns all 20 denoised modes and their confidence logits ("all_trajectory", "all_cls") so the
candidate-level analysis can score them. The executed trajectory (argmax mode) is unchanged."""
