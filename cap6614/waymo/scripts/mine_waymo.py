"""Run the frozen v2 NAVSIM miner (CAP_6614_project/scripts/criticality_v2_features.py, unchanged) on the
converted Waymo Perception validation logs, then apply the frozen v2 tiers (criticality_v2_tiers.CRIT).

Scenes: every 2 Hz frame with >= 3 history frames (1.5 s) and >= 8 future frames (4 s), the NAVSIM scene shape.
Also writes the scene filter (tokens + log names) used by the scorer and planners.

  python mine_waymo.py [--root waymo/data/perception_val] [--workers 8]
"""
import argparse
import glob
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("CAP_ROOT", HERE.parents[1])) / "waymo"   # data root
sys.path.insert(0, str(HERE.parents[1] / "scripts"))   # the frozen miner code
import criticality as C  # noqa: E402
import criticality_v2_features as V  # noqa: E402
import criticality_v2_tiers as T  # noqa: E402

SPLIT = "waymo_val"
HIST = 3


def scenes_of(frames):
    return [k for k in range(HIST, len(frames) - C.FUT)]


def do_log(path):
    frames = C.pickle_load(path)
    rows = []
    for k in scenes_of(frames):
        r = V.scene_v2(frames, k)
        r["log_name"] = frames[k]["log_name"]
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(W / "data/perception_val"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    logs = sorted(glob.glob(f"{a.root}/navsim_logs/{SPLIT}/*.pkl"))
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(do_log, logs):
            rows += r
    df = pd.DataFrame(rows).sort_values(["log_name", "token"]).reset_index(drop=True)
    out = W / "data/criticality"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "waymo_val_features_v2.csv", index=False)
    # frozen tiers, same code path as navtest (criticality_v2_tiers.main)
    lab = pd.DataFrame({"token": df["token"], "log_name": df["log_name"]})
    for ti, tier in enumerate(T.TIERS):
        any_ = pd.Series(False, index=df.index)
        for name, (_, _, vals, _) in T.CRIT.items():
            if vals is None:
                continue
            f = T.flag(df, name, vals[ti])
            lab[f"{tier}_{name}"] = f
            any_ |= f
        lab[tier] = any_
    lab.to_csv(out / "waymo_val_tiers_v2.csv", index=False)
    yaml.safe_dump({"log_names": sorted(df["log_name"].unique().tolist()), "tokens": df["token"].tolist()},
                   open(out / "waymo_val_scene_filter.yaml", "w"))
    print(f"{len(df)} scenes from {len(logs)} logs; " + ", ".join(f"{t}={int(lab[t].sum())}" for t in T.TIERS))


if __name__ == "__main__":
    main()
