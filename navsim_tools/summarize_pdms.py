"""Summarize a run_pdm_score.py output CSV and check it against the Phase 1 gate.

run_pdm_score.py silently drops failed scenes (valid=False) from the mean, so a run
with missing sensors can print a plausible PDMS over fewer scenes. This script
reports the valid count against the full navtest size before trusting the number.

Usage: python summarize_pdms.py <results.csv> [--expected-n 12146] [--target 93.3]
"""
import argparse

import pandas as pd

SUBSCORES = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "comfort",
    "ego_progress",
]

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--expected-n", type=int, default=12146)
ap.add_argument("--target", type=float, default=93.3)
args = ap.parse_args()

df = pd.read_csv(args.csv, index_col=0)
df = df[df.token != "average"]
valid = df[df.valid.astype(str) == "True"]
n_valid, n_total = len(valid), len(df)

print(f"rows: {n_total}   valid: {n_valid}   failed: {n_total - n_valid}   expected: {args.expected_n}")
for c in SUBSCORES:
    print(f"  {c:32s} {100 * valid[c].mean():6.2f}")
pdms = 100 * valid.score.mean()
# per-scene std -> naive 95% CI (ignores within-log correlation; see plan review)
ci = 1.96 * 100 * valid.score.std() / n_valid ** 0.5
print(f"  {'PDMS':32s} {pdms:6.2f}   (naive 95% CI +/- {ci:.2f})")

complete = n_valid == args.expected_n
print(f"\ncomplete navtest: {'YES' if complete else 'NO'}")
print(f"gap to published {args.target}: {pdms - args.target:+.2f} PDMS")
if not complete:
    print("NOT a valid Phase 1 gate result -- scenes are missing or failed.")
