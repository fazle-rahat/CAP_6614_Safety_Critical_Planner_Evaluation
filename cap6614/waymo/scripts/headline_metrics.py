"""Headline scores, navtest vs Waymo (Figure W1, Section 6.1): waymo/results/headline_metrics.csv.

For every planner, the mean of each NAVSIM sub-metric and of the PDM Score (x 100) and the strict safe-scene rate
(% of scenes with NC = 1, DAC = 1 and TTC = 1), on
  navtest  all 12,146 scenes                        (the planners' navtest runs in $XP_ROOT/results/<exp>/)
  waymo    all 5,415 scored scenes ("all") and the 5,255 human-feasible scenes ("hf")   ($CAP_ROOT/waymo/results/<exp>/)
The human reference is reported on Waymo only (it passes every navtest gate by construction).

  python headline_metrics.py
"""
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CAP = Path(os.environ.get("CAP_ROOT", REPO / "cap6614"))
XP = Path(os.environ.get("XP_ROOT", REPO / "cross_paradigm"))
W = CAP / "waymo"
METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort",
           "ego_progress", "score"]
SAFE = METRICS[:3]
RUNS = [("Drive-JEPA", "drivejepa_navtest", "drivejepa_waymo_val"),
        ("WoTE", "wote_navtest", "wote_waymo_val"),
        ("DiffusionDrive", "diffusiondrive_navtest", "diffusiondrive_waymo_val"),
        ("AutoVLA", "autovla_navtest_greedy", "autovla_waymo_val_greedy"),
        ("Human", None, "human_waymo_val_map2")]


def scores(run_dir):
    """Per-scene table of the newest NAVSIM result CSV in run_dir (the 'average' row removed)."""
    r = pd.read_csv(sorted(Path(run_dir).glob("2*.csv"))[-1], index_col=0)
    return r[r.token != "average"].set_index("token")


def row(planner, dataset, subset, r):
    out = dict(planner=planner, dataset=dataset, subset=subset, n=len(r))
    out.update({m: round(100 * r[m].astype(float).mean(), 2) for m in METRICS})
    out["strict_safe"] = round(100 * (r[SAFE].astype(float) == 1).all(axis=1).mean(), 2)
    return out


feasible = pd.read_csv(W / "data/criticality/waymo_val_human_feasible.csv").token
rows = []
for planner, nav, way in RUNS:
    if nav:
        rows.append(row(planner, "navtest", "all", scores(XP / "results" / nav)))
    r = scores(W / "results" / way)
    rows.append(row(planner, "waymo", "all", r))
    rows.append(row(planner, "waymo", "hf", r.loc[r.index.intersection(feasible)]))
out = pd.DataFrame(rows)
out.to_csv(W / "results/headline_metrics.csv", index=False)
print(out.to_string(index=False))
