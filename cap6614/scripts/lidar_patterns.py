"""List the current-frame LiDAR sweep of every navtest scene, for stream_lidar_subset.sh.

WoTE and DiffusionDrive read only the LiDAR sweep at the decision moment (frame index 3 of the 4 history frames),
so only those 12,146 MergedPointCloud files are extracted from the 32 OpenScene test LiDAR shards instead of the
whole archive. Each line is a tar member path:
  openscene-v1.1/sensor_blobs/test/<log>/MergedPointCloud/<token>.pcd

  python lidar_patterns.py [--out $CAP_ROOT/data/lidar_dl/patterns.txt]
Needs: $OPENSCENE_DATA_ROOT/navsim_logs/test/*.pkl and the devkit's navtest scene filter ($NAVSIM_DEVKIT_ROOT).
"""
import argparse
import os
import pickle
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(os.environ.get("CAP_ROOT", Path(__file__).resolve().parents[1]))
                                     / "data/lidar_dl/patterns.txt"))
args = ap.parse_args()

devkit = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
cfg = yaml.safe_load(open(devkit / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"))
tokens = set(cfg["tokens"])
logs = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs/test"

lines = []
for log in cfg["log_names"]:
    for frame in pickle.load(open(logs / f"{log}.pkl", "rb")):
        # a scene token is the token of its decision-moment frame
        if frame["token"] in tokens:
            lines.append(f"openscene-v1.1/sensor_blobs/test/{frame['lidar_path']}")
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} LiDAR files for {len(tokens)} navtest scenes -> {out}")
