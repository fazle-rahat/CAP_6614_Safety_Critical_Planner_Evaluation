"""Earlier single-tier criticality labels (295 navtest scenes) from the criticality.py features.

A scene is critical if any of these holds in the logged data (thresholds set by spot-checking camera frames):
  c_ttc         TTC < 2 s to a lead, crossing or vulnerable road user (< 1 s for an oncoming one)
  c_close_pass  box-to-box gap < 0.5 m to a moving agent
  c_vru_close   pedestrian or cyclist closer than 1 m while the ego moves faster than 1 m/s
  c_hard_brake  human deceleration > 2.5 m/s^2
The frozen v2 tiers replaced this set. The analyses use it only to keep these scenes out of the "ordinary" pool, and
it defines the navtest_critical split (devkit_patch/config) used for the all-256-candidate WoTE check.

  python criticality.py --out data/criticality/navtest_features.csv
  python criticality_v1_labels.py --features data/criticality/navtest_features.csv \
      --out data/criticality/navtest_criticality.csv [--navtest-failures tokens.csv]
--navtest-failures (optional): a CSV with a 'token' column of WorldEngine's navtest_failures scenes; adds the
in_navtest_failures column of the included file.
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--navtest-failures", default=None)
a = ap.parse_args()

d = pd.read_csv(a.features)
if a.navtest_failures:
    d["in_navtest_failures"] = d.token.isin(pd.read_csv(a.navtest_failures).token)
rel = d.ttc_relation
d["c_ttc"] = ((d.ttc_min < 2.0) & rel.isin(["lead", "crossing", "vru"])) | ((d.ttc_min < 1.0) & (rel == "oncoming"))
d["c_close_pass"] = d.gap_min < 0.5
d["c_vru_close"] = d.vru_min < 1.0
d["c_hard_brake"] = d.decel_max > 2.5
crit = ["c_ttc", "c_close_pass", "c_vru_close", "c_hard_brake"]
d["critical"] = d[crit].any(axis=1)
d["n_criteria"] = d[crit].sum(axis=1)
d.to_csv(a.out, index=False)
print(f"{int(d.critical.sum())} critical scenes of {len(d)};", {c: int(d[c].sum()) for c in crit})
