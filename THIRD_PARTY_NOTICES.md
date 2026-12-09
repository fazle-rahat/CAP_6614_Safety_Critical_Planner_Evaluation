# Third-party code, models and data

This project evaluates released planners; it trains no model. The table lists every external codebase the
repository uses, what is included here, and what we changed. Everything not listed is our own code (MIT, see
`LICENSE`).

| Component | Upstream | Licence | In this repository | Our changes |
|---|---|---|---|---|
| NAVSIM v1.1 devkit + Drive-JEPA planner | [linhanwang/Drive-JEPA](https://github.com/linhanwang/Drive-JEPA) @ `e21f474` (`navsim_v1/`), built on [autonomousvision/navsim](https://github.com/autonomousvision/navsim) | Apache-2.0 | Not included: clone it. `devkit_patch/` holds our patch and configs. | `devkit_patch/drive_jepa_msda_pytorch.patch`: optional pure-PyTorch deformable attention (mmcv 1.7.2's CUDA kernel returns zeros on H100). `devkit_patch/config/`: agent configs for WoTE, DiffusionDrive and the replay agent, plus the `navtest_critical` / `navtest_sub2k` splits. |
| WoTE | [liyingyanUCAS/WoTE](https://github.com/liyingyanUCAS/WoTE) @ `298957c` | Apache-2.0 (`cap6614/wote_pkg/LICENSE`) | `cap6614/wote_pkg/` (agent, model, TransFuser backbone) | Import paths re-homed to `wote_pkg.*`; `SensorConfig.build_tfu_sensors` (absent from the v1.1 devkit) inlined; asset paths read from `$WOTE_ASSETS`; `is_eval=True` set in `initialize()`. Model code unchanged. |
| DiffusionDrive | [hustvl/DiffusionDrive](https://github.com/hustvl/DiffusionDrive) @ `9b52ed0` | MIT (`cross_paradigm/pkgs/dd_pkg/LICENSE`) | `cross_paradigm/pkgs/dd_pkg/` | Import paths re-homed; sensor config limited to the inputs the model reads; test-time forward also returns all 20 modes and their logits. Executed trajectory unchanged. |
| AutoVLA | [ucla-mobility/AutoVLA](https://github.com/ucla-mobility/AutoVLA) | UCLA Academic Software License (no redistribution) | **Not included.** `cross_paradigm/scripts/autovla/autovla_common.py` is a placeholder that documents the interface. | Our own code: input builder, checkpoint converter, vLLM generation, replay scoring (`cross_paradigm/scripts/autovla/`, `cross_paradigm/pkgs/replay_pkg/`). |
| Waymo Open Dataset protos | [waymo-research/waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset) | Apache-2.0 (`cap6614/waymo/protos_src/LICENSE`) | `cap6614/waymo/protos_src/` (the three `.proto` files we need) and their compiled `_pb2.py` modules in `cap6614/waymo/scripts/waymo_open_dataset/`. | None; compiled with protoc for protobuf 4.25 so the converter needs no TensorFlow. |

## Data

* **nuPlan / OpenScene / NAVSIM navtest** (nuPlan dataset licence, CC BY-NC-SA 4.0). Not included. The
  repository includes scene-level labels we derived from it (`cap6614/data/criticality/`, see the README there).
  `docs/figures/case_drivejepa_selection_failure.png` shows nuPlan camera images and map data of one navtest
  scene (token `b5b57305df6f5b99`), shared under the same CC BY-NC-SA 4.0 terms with attribution to Motional
  (nuPlan) and OpenDriveLab (OpenScene).
* **Waymo Open Dataset, Perception v1.4.3** (Waymo Dataset License Agreement for Non-Commercial Use). Not included,
  and no Waymo-derived data is included. Every Waymo file is regenerated from the raw segments by the scripts in
  `cap6614/waymo/scripts/`.

## Checkpoints (download separately)

| Planner | Checkpoint used | Source |
|---|---|---|
| Drive-JEPA | `drive_jepa_perception_based_agent_vitl.ckpt` (perception-based, ViT-L, NAVSIM v1) | `huggingface-cli download LinhanWang/Drive-JEPA --repo-type dataset` |
| WoTE | `epoch=29-step=19950.ckpt`, `resnet34.pth`, `extra_data/planning_vb/` (256 anchors, PDM-score targets) | Google Drive folder linked from the WoTE README |
| DiffusionDrive | `diffusiondrive_navsim_88p1_PDMS.ckpt`, `resnet34_a1_in1k.bin`, `kmeans_navsim_traj_20.npy` | DiffusionDrive README (Hugging Face `hustvl/DiffusionDrive`) |
| AutoVLA | `AutoVLA_PDMS_89.ckpt`, `agent_vocab.pkl`, base `Qwen/Qwen2.5-VL-3B-Instruct` | AutoVLA README (subject to its licence) |
