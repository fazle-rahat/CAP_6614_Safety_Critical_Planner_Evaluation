"""generate.py shards -> replay npz for replay_pkg.ReplayAgent (scored by dump_driver.py with AGENT=replay).

Proposal 0 is the greedy decode, which AutoVLA executes (its own inference samples at T=0.01); proposals 1..N are
the T=0.9 samples. own_score = summed log-prob of the generated sequence (the plan's ranking rule); the action-only
log-prob is kept as own_score_act. A decode with fewer than 8 poses cannot be scored: it is replaced by a standing
trajectory and ranked last (own_score = -1e9), and counted.

  python to_replay.py --glob 'gen_navtest_greedy.s*of4.jsonl' --out replay_navtest_greedy.npz
"""
import argparse
import glob
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--glob", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

rows = {}
for f in sorted(glob.glob(args.glob)):
    for line in open(f):
        r = json.loads(line)
        rows[r["token"]] = r
rows = [rows[t] for t in sorted(rows)]
K = 1 + max(len(r["samples"]) for r in rows)
N = len(rows)
prop = np.zeros((N, K, 8, 3))
own = np.full((N, K), -1e9)
own_act = np.full((N, K), -1e9)
bad = np.zeros((N, K), bool)
for i, r in enumerate(rows):
    for j, s in enumerate([r["greedy"]] + r["samples"]):
        t = np.asarray(s["traj"], np.float64).reshape(-1, 3)
        if len(t) < 8:
            bad[i, j] = True
            continue
        prop[i, j] = t[:8]
        own[i, j], own_act[i, j] = s["lp_full"], s["lp_act"]
np.savez(args.out, tokens=np.array([r["token"] for r in rows]), proposals=prop, own_score=own,
         own_score_act=own_act, chosen=np.zeros(N, int), invalid=bad)
agree = np.mean(np.argmax(own, 1) == 0)
print(f"{args.out}: N={N} K={K} invalid decodes {bad.sum()} (greedy {bad[:, 0].sum()}); "
      f"greedy is the top-log-prob proposal in {100 * agree:.1f}% of scenes")
