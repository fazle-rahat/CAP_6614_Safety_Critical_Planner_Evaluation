"""AutoVLA inputs per scene, built the way AutoVLA's own VlaAgent.compute_features does (navsim/agents/vla_agent.py):
current-frame ego velocity/acceleration (2-vectors, local frame), the driving command as AutoVLA's text label, and
the CAM_F0/L0/R0 image paths of the 4 history frames (AutoVLA.get_prompt reads only those three cameras).
Scenes come from the devkit's own filter_scenes, so the token set and history frames match the scorer exactly.

Run in the drive-jepa env (source NAVSIM_Drive_JEPA/env.sh):
    python build_inputs.py --split navtest --out $X/results/autovla/inputs_navtest.jsonl
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.common.dataloader import filter_scenes

COMMANDS = ["TURN LEFT", "KEEP FORWARD", "TURN RIGHT", "UNKNOWN"]    # vla_agent.py, argmax of driving_command
CAMS = {"front_camera": "CAM_F0", "front_left_camera": "CAM_L0", "front_right_camera": "CAM_R0"}

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="navtest")
ap.add_argument("--out", required=True)
args = ap.parse_args()

devkit = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
cfg_dir = devkit / "navsim/planning/script/config/common/train_test_split"
split_cfg = OmegaConf.load(cfg_dir / f"{args.split}.yaml")
data_split = split_cfg.data_split
filter_name = split_cfg.defaults[0]["scene_filter"] if "defaults" in split_cfg else args.split
scene_filter = instantiate(OmegaConf.load(cfg_dir / "scene_filter" / f"{filter_name}.yaml"))
data_path = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs" / data_split
blobs = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "sensor_blobs" / data_split

scenes = filter_scenes(data_path, scene_filter)
n_hist = scene_filter.num_history_frames
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
missing = 0
with open(args.out, "w") as fh:
    for token, frames in scenes.items():
        hist = frames[:n_hist]
        cur = hist[-1]
        assert cur["token"] == token
        dyn = cur["ego_dynamic_state"]
        images = {k: [str(blobs / f["cams"][c]["data_path"]) for f in hist] for k, c in CAMS.items()}
        missing += sum(not os.path.exists(p) for v in images.values() for p in v)
        fh.write(json.dumps({
            "token": token,
            "log": cur["log_name"],
            "velocity": [float(dyn[0]), float(dyn[1])],
            "acceleration": [float(dyn[2]), float(dyn[3])],
            "command": COMMANDS[int(np.argmax(cur["driving_command"]))],
            "images": images,
        }) + "\n")
print(f"{len(scenes)} scenes -> {args.out}; missing image files: {missing}")
