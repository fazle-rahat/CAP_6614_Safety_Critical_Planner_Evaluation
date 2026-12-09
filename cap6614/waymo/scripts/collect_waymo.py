"""Collect dump_driver.py output (results/<exp>/proposals/props_*.jsonl) into one .npz in the common schema:

  token (N,)  log (N,)  proposals (N,K,8,3) float64  own_score (N,K)  chosen (N,)
  sim_sub (N,K,M) and sim_final (N,K): devkit PDM sub-scores / PDMS, NaN where a proposal was not scored
  scored (N,K) bool   g2 (N,) bool   metrics (M,) names

  python collect.py --exp drivejepa_navtest [--split navtest]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "time_to_collision_within_bound", "ego_progress", "comfort"]
# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[3]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


X = (CAP_ROOT / "waymo")  # Waymo copy of Cross_paradigm/scripts/collect.py: only this path changed

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--split", default="test", help="navsim_logs sub-folder, for the token -> log map")
args = ap.parse_args()

tok2log = {}
import pickle  # noqa: E402
for p in glob.glob(os.path.join(os.environ.get("OPENSCENE_DATA_ROOT",
                                "dataset"), "navsim_logs", args.split, "*.pkl")):
    for f in pickle.load(open(p, "rb")):
        tok2log[f["token"]] = f["log_name"]

rows = {}
for f in glob.glob(str(X / "results" / args.exp / "proposals" / "*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        rows[r["token"]] = r                     # requeued jobs may repeat a scene; keep the last
rows = [rows[t] for t in sorted(rows)]
N, K = len(rows), max(len(r["proposals"]) for r in rows)

prop = np.full((N, K, 8, 3), np.nan)
own = np.full((N, K), -np.inf)
sub = np.full((N, K, len(METRICS)), np.nan)
fin = np.full((N, K), np.nan)
scored = np.zeros((N, K), bool)
chosen = np.zeros(N, int)
g2 = np.zeros(N, bool)
n_err = 0
for i, r in enumerate(rows):
    k = len(r["proposals"])
    prop[i, :k] = np.asarray(r["proposals"], np.float64)
    own[i, :k] = r["own_score"]
    chosen[i] = r["selected_idx"]
    g2[i] = r["g2_selected_matches_executed"]
    for j, t in zip(r["scored_idx"], r["true"]):
        if "error" in t:
            n_err += 1
            continue
        scored[i, j] = True
        fin[i, j] = t["score"]
        sub[i, j] = [t[m] for m in METRICS]
    # the executed trajectory's official score must equal its re-score (same cache, same scorer)
    assert abs(fin[i, chosen[i]] - r["selected_result"]["score"]) < 1e-6, r["token"]

out = X / "dumps" / f"{args.exp}.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, token=np.array([r["token"] for r in rows]),
                    log=np.array([tok2log[r["token"]] for r in rows]), proposals=prop, own_score=own,
                    chosen=chosen, sim_sub=sub, sim_final=fin, scored=scored, g2=g2, metrics=np.array(METRICS))
print(f"{out}: N={N} K={K} scored/scene={scored.sum(1).mean():.1f} scoring errors={n_err} "
      f"G2={g2.mean() * 100:.2f}% selected PDMS={np.mean(fin[np.arange(N), chosen]) * 100:.2f}")
