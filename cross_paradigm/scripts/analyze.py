"""Generation / selection decomposition for one or more dumps (common schema from collect.py).

Per model (all in PDMS points, x100):
  Selected         score of the executed proposal
  Oracle@K         best simulator score among the model's own top-K (K = 1, 4, 8, 16, 20, all scored)
  Random@K         mean simulator score of the own top-K (expected score of a uniform pick among them)
  SelGap           Oracle@20 - Selected
  SelEff           (Selected - Random@20) / (Oracle@20 - Random@20)   0 = random among top-20, 1 = perfect
  RankExec         mean simulator rank of the executed proposal among the scored ones (1 = best, ties share)
  d_<metric>       sub-metric anatomy: mean(sub-metric of the Oracle@20 proposal - of the executed one)
95% CIs: bootstrap over logs (B resamples of the log set; scene means within each resample).
G4 checks: Oracle@1 == Selected when the executed proposal is the own argmax; Oracle@K non-decreasing; Random@K <= Oracle@K.

  python analyze.py dumps/drivejepa_navtest.npz dumps/wote_navtest.npz ... [--human results/human.csv] [--B 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KS = [1, 4, 8, 16, 20]

ap = argparse.ArgumentParser()
ap.add_argument("dumps", nargs="+")
ap.add_argument("--B", type=int, default=2000)
# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


ap.add_argument("--out", default=str(XP_ROOT / "results/summary.csv"))
args = ap.parse_args()


def per_scene(d):
    fin, own, chosen, sub = d["sim_final"], d["own_score"], d["chosen"], d["sim_sub"]
    N = len(fin)
    order = np.argsort(-own, axis=1, kind="stable")
    ranked = np.take_along_axis(fin, order, 1)                 # simulator score in own-rank order (NaN = unscored)
    sel = fin[np.arange(N), chosen]
    cols = {"token": d["token"], "log": d["log"], "Selected": sel}
    for k in KS + [None]:
        top = ranked[:, :k]
        tag = "all" if k is None else k
        cols[f"Oracle@{tag}"] = np.nanmax(top, 1)
        cols[f"Random@{tag}"] = np.nanmean(top, 1)
    cols["RankExec"] = 1 + np.sum(fin > sel[:, None], 1)
    # sub-metric anatomy at the Oracle@20 proposal (prefer the executed one when it ties the best)
    top20 = order[:, :20]
    f20 = np.take_along_axis(fin, top20, 1)
    best = top20[np.arange(N), np.nanargmax(f20, 1)]
    best = np.where(sel >= np.nanmax(f20, 1), chosen, best)
    for m, name in enumerate(d["metrics"]):
        cols[f"d_{name}"] = sub[np.arange(N), best, m] - sub[np.arange(N), chosen, m]
    return pd.DataFrame(cols)


def summarize(df):
    s = {c: df[c].mean() for c in df.columns if c not in ("token", "log")}
    s["SelGap"] = s["Oracle@20"] - s["Selected"]
    den = s["Oracle@20"] - s["Random@20"]
    s["SelEff"] = (s["Selected"] - s["Random@20"]) / den if den > 0 else np.nan
    return s


def bootstrap(df, B, rng):
    logs = df["log"].unique()
    groups = {l: g for l, g in df.groupby("log")}
    draws = []
    for _ in range(B):
        pick = rng.choice(logs, len(logs), replace=True)
        draws.append(summarize(pd.concat([groups[l] for l in pick])))
    return pd.DataFrame(draws)


rng = np.random.default_rng(0)
rows = []
for path in args.dumps:
    d = dict(np.load(path, allow_pickle=False))
    name = Path(path).stem
    df = per_scene(d)
    df.to_csv(Path(args.out).parent / f"per_scene_{name}.csv", index=False)
    s = summarize(df)
    bs = bootstrap(df, args.B, rng)
    # G4 sanity
    orc = [s[f"Oracle@{k}"] for k in KS]
    exec_is_top = np.mean(d["chosen"] == np.argmax(d["own_score"], 1))
    g4 = (all(np.diff(orc) >= -1e-12) and all(s[f"Random@{k}"] <= s[f"Oracle@{k}"] + 1e-12 for k in KS)
          and (exec_is_top < 1 or abs(s["Oracle@1"] - s["Selected"]) < 1e-9))
    row = {"model": name, "N": len(df), "logs": df["log"].nunique(), "K": d["own_score"].shape[1],
           "scored_per_scene": d["scored"].sum(1).mean(), "G2_pct": 100 * d["g2"].mean(), "G4": g4}
    for key, v in s.items():
        scale = 1 if key in ("SelEff", "RankExec") else 100
        lo, hi = np.nanpercentile(bs[key], [2.5, 97.5])
        row[key], row[key + "_lo"], row[key + "_hi"] = v * scale, lo * scale, hi * scale
    rows.append(row)
    print(f"{name}: N={len(df)} logs={row['logs']} G2={row['G2_pct']:.1f}% G4={g4}  "
          f"Selected {row['Selected']:.2f} [{row['Selected_lo']:.2f},{row['Selected_hi']:.2f}]  "
          f"Oracle@20 {row['Oracle@20']:.2f}  Random@20 {row['Random@20']:.2f}  "
          f"SelGap {row['SelGap']:.2f} [{row['SelGap_lo']:.2f},{row['SelGap_hi']:.2f}]  SelEff {row['SelEff']:.3f}")
pd.DataFrame(rows).to_csv(args.out, index=False)
print(f"wrote {args.out}")
