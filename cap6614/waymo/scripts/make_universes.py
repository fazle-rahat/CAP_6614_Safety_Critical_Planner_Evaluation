"""Scene universes for the Waymo analyses, built from the scorer's per-scene results.

waymo_val_human_feasible.csv  (primary universe, 5,255 scenes)
    Scenes where the logged human trajectory passes every safety gate: NC = 1, DAC = 1 and TTC = 1. On navtest the
    human passes all of them by construction; on Waymo it fails 160 scenes (mostly passing parked cars closer than
    the scorer's ego width allows), so restricting to these restores the navtest condition that every strict failure
    belongs to the planner.
waymo_val_navsim_curated.csv  (post-hoc check, 1,076 scenes)
    NAVSIM's own split curation applied unchanged: keep a scene only if the constant-velocity agent scores
    PDMS <= 0.8 and the human scores PDMS >= 0.8.

Inputs: the newest result CSV of the human run (EXP human_waymo_val_map2) and of the constant-velocity run
(EXP cv_waymo_val), both from score_agent.sbatch, and waymo_val_features_v2.csv (for the segment name).

  python make_universes.py [--human-exp human_waymo_val_map2] [--cv-exp cv_waymo_val]
"""
import argparse
import os
from pathlib import Path

import pandas as pd

W = Path(os.environ.get("CAP_ROOT", Path(__file__).resolve().parents[2])) / "waymo"
SAFE = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"]


def scores(exp):
    """Per-scene NAVSIM result table of the newest run of experiment exp (the 'average' row removed)."""
    csv = sorted((W / "results" / exp).glob("2*.csv"))[-1]
    r = pd.read_csv(csv, index_col=0)
    return r[r.token != "average"].set_index("token")


ap = argparse.ArgumentParser()
ap.add_argument("--human-exp", default="human_waymo_val_map2")
ap.add_argument("--cv-exp", default="cv_waymo_val")
ap.add_argument("--out-dir", default=str(W / "data/criticality"))
args = ap.parse_args()
out = Path(args.out_dir)

seg = pd.read_csv(W / "data/criticality/waymo_val_features_v2.csv", usecols=["token", "log_name"]).set_index("token")
human = scores(args.human_exp)
cv = scores(args.cv_exp)

feasible = human[(human[SAFE].astype(float) == 1).all(axis=1)].index
hf = seg.loc[seg.index.intersection(feasible)].reset_index().sort_values(["log_name", "token"])
hf.to_csv(out / "waymo_val_human_feasible.csv", index=False)

both = cv.index.intersection(human.index)
cur = pd.DataFrame({"cv": cv.loc[both, "score"].astype(float), "human": human.loc[both, "score"].astype(float)})
cur = cur[(cur.cv <= 0.8) & (cur.human >= 0.8)]
cur = cur.join(seg, how="left").reset_index()[["token", "log_name", "cv", "human"]]
cur.to_csv(out / "waymo_val_navsim_curated.csv", index=False)

print(f"human-feasible: {len(hf)} of {len(human)} scored scenes")
print(f"NAVSIM-curated: {len(cur)} scenes from {cur.log_name.nunique()} segments")
