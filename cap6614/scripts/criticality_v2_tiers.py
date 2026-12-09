"""Apply v2 thresholds to the v2 features: per-criterion flag counts over the sweep grids and the nested
strict / moderate / lenient tier labels. Uses FEATURES ONLY (no planner result), so it can run before thresholds
are frozen.

  python criticality_v2_tiers.py [--features data/criticality/navtest_features_v2.csv]
                                 [--labels-out data/criticality/navtest_tiers_v2.csv] [--grid-out results/v2_grid_counts.csv]
"""
import argparse

import numpy as np
import pandas as pd

# (feature, direction, tier values strict/moderate/lenient, sweep grid). direction "<": flag if feature < value.
CRIT = {  # FROZEN 25 Nov 2026, published values only (data/criticality/threshold_sources.csv); None = context only
    "ttc":     ("ttc3_min", "<", (1.0, 1.5, 2.0), [1.0, 1.22, 1.5, 2.0, 3.0]),
    "ttc_onc": ("ttc3_min", "<", (1.0, 1.0, 1.0), [1.0]),                      # oncoming: artifact control
    "pet":     ("pet_min", "<", (1.0, 1.5, 2.0), [1.0, 1.5, 2.0]),
    "drac":    ("drac_max", ">", (5.0, 3.4, 3.35), [3.35, 3.4, 3.5, 5.0, 6.0]),
    "lat_gap": ("lat_gap_min", "<", (0.5, 0.5, 0.5), [0.5]),                  # geometry-derived, no published value
    "ped":     ("ped_min", "<", (1.0, 1.0, 1.5), [1.0, 1.5]),
    "bike":    ("bike_min", "<", (0.91, 1.5, 2.0), [0.91, 1.0, 1.5, 2.0]),
    "brake":   ("decel_ax_near", ">", None, [2.94, 3.4, 4.41]),
    "swerve":  ("lat_acc_near", ">", None, [4.9, 6.9]),
}
TIERS = ("strict", "moderate", "lenient")


def flag(df, name, val):
    col, d, _, _ = CRIT[name]
    x = df[col].astype(float)
    f = (x < val) if d == "<" else (x > val)
    if name == "ttc":
        f &= df["ttc3_relation"].fillna("") != "oncoming"
    if name == "ttc_onc":
        f &= df["ttc3_relation"].fillna("") == "oncoming"
    return f.fillna(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/criticality/navtest_features_v2.csv")
    ap.add_argument("--labels-out", default="data/criticality/navtest_tiers_v2.csv")
    ap.add_argument("--grid-out", default="results/v2_grid_counts.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.features)
    print(f"{len(df)} scenes")
    rows = []
    for n, (col, d, tv, grid) in CRIT.items():
        for v in grid:
            rows.append(dict(criterion=n, feature=col, op=d, value=v, n=int(flag(df, n, v).sum())))
    g = pd.DataFrame(rows)
    g.to_csv(a.grid_out, index=False)
    print(g.pivot_table(index="criterion", columns="value", values="n").to_string())
    out = df[["token", "log_name"]].copy()
    for k, t in enumerate(TIERS):
        any_ = np.zeros(len(df), bool)
        for n, (_, _, tv, _) in CRIT.items():
            if tv is None:
                continue
            f = flag(df, n, tv[k]).values
            out[f"{t}_{n}"] = f
            any_ |= f
        out[t] = any_
        print(f"{t:8s} {any_.sum():5d} scenes  " + "  ".join(f"{n}={int(out[f'{t}_{n}'].sum())}" for n in CRIT if CRIT[n][2]))
    assert (out["strict"] <= out["moderate"]).all() and (out["moderate"] <= out["lenient"]).all(), "tiers not nested"
    out.to_csv(a.labels_out, index=False)
    print(f"wrote {a.labels_out}, {a.grid_out}")


if __name__ == "__main__":
    main()
