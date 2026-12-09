"""Planner evaluation on a set of criticality tiers, for navtest or Waymo, with the definitions of the existing v2
analyses (presentation/build/bin_metrics.py, Cross_paradigm/scripts/matched_control_bins.py, waymo_eval.py):

  bins     Strict, Moderate, Lenient (cumulative), Moderate − Strict, Lenient − Moderate (exclusive), Not critical.
           Per bin and planner: PDMS, strict-safe rate, selector error P(not safe | safe candidate) for the
           candidate-scoring planners; each as a difference vs Not critical, 95% bootstrap over logs/segments
           (one multinomial log weight vector per resample, shared by both sides, B = 2000).
  matched  k = 3 matched Not-critical controls per critical scene: exact on city x intersection, nearest on ego
           speed and log(1 + moving agents within 20 m), caliper 0.25 SD, without replacement, seed 0.
           Pool: not lenient (navtest additionally excludes v1-critical scenes, as in the v2 navtest analysis).
           Sets: strict, moderate, lenient, the two exclusive bands and the three moderate families.
Strict-safe = NC = 1 and DAC = 1 and TTC = 1. Waymo universe: human-feasible scenes (default) or all scored.

  python tier_eval.py --dataset navtest|waymo --tiers <tiers.csv> --out <dir> [--all-scenes] [--speed 0.3 20] [--B 2000]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


P = CAP_ROOT
X = XP_ROOT
W = P / "waymo"
SAFE = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")
last = lambda d: sorted(glob.glob(str(d / "2*.csv")))[-1]
CFG = {
    "navtest": dict(
        feats=P / "data/criticality/navtest_features_v2.csv", ctx=P / "data/criticality/navtest_context.csv",
        csv={"Drive-JEPA": latest_csv(X / "results/drivejepa_navtest"),
             "WoTE": latest_csv(X / "results/wote_navtest"),
             "DiffusionDrive": latest_csv(X / "results/diffusiondrive_navtest"),
             "AutoVLA": latest_csv(X / "results/autovla_navtest_greedy"),
             "Human": latest_csv(XP_ROOT / "results/human_navtest")},
        dumps={p: X / "dumps" / f"{e}.npz" for p, e in
               [("Drive-JEPA", "drivejepa_navtest"), ("WoTE", "wote_navtest"), ("DiffusionDrive", "diffusiondrive_navtest")]}),
    "waymo": dict(
        feats=W / "data/criticality/waymo_val_features_v2.csv", ctx=W / "data/criticality/waymo_val_context.csv",
        csv={p: last(W / "results" / e) for p, e in
             [("Drive-JEPA", "drivejepa_waymo_val"), ("WoTE", "wote_waymo_val"), ("DiffusionDrive", "diffusiondrive_waymo_val"),
              ("AutoVLA", "autovla_waymo_val_greedy"), ("Human", "human_waymo_val_map2")]},
        dumps={p: W / "dumps" / f"{e}.npz" for p, e in
               [("Drive-JEPA", "drivejepa_waymo_val"), ("WoTE", "wote_waymo_val"), ("DiffusionDrive", "diffusiondrive_waymo_val")]}),
}
BINS = ["Strict", "Moderate", "Lenient", "Moderate − Strict", "Lenient − Moderate", "Not critical"]

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=list(CFG), required=True)
ap.add_argument("--tiers", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--all-scenes", action="store_true")
ap.add_argument("--speed", type=float, nargs=2, default=None, help="restrict to lo <= speed0 <= hi")
ap.add_argument("--universe", default=None, help="CSV with a token column: restrict the scenes to these")
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--caliper", type=float, default=0.25)
args = ap.parse_args()
cfg = CFG[args.dataset]
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- scenes
T = pd.read_csv(args.tiers).drop(columns="log_name")
D = (pd.read_csv(cfg["feats"])[["token", "log_name", "speed0", "n_dyn_20m"]]
     .merge(T, on="token").merge(pd.read_csv(cfg["ctx"]), on="token").set_index("token"))
for c in D.columns:
    if c.startswith(("strict", "moderate", "lenient")):
        D[c] = D[c].astype(bool)
if args.dataset == "waymo":
    scored = pd.read_csv(cfg["csv"]["Human"]).token
    D = D.loc[D.index.intersection(scored)]
    if not args.all_scenes:
        D = D.loc[D.index.intersection(pd.read_csv(W / "data/criticality/waymo_val_human_feasible.csv").token)]
    pool_mask = ~D.lenient
else:
    v1 = pd.read_csv(P / "data/criticality/navtest_criticality.csv")[["token", "critical"]].set_index("token").critical
    D["v1_critical"] = v1.reindex(D.index).fillna(False).astype(bool)
    pool_mask = ~(D.lenient | D.v1_critical)
if args.universe:
    D = D.loc[D.index.intersection(pd.read_csv(args.universe).token)]
    pool_mask = pool_mask.reindex(D.index)
if args.speed:
    D = D[(D.speed0 >= args.speed[0]) & (D.speed0 <= args.speed[1])]
    pool_mask = pool_mask.reindex(D.index)
D["ldens"] = np.log1p(D.n_dyn_20m)
col = lambda t, n: D[f"{t}_{n}"] if f"{t}_{n}" in D else pd.Series(False, index=D.index)
FAM = {"family: longitudinal (TTC, DRAC)": col("moderate", "ttc") | col("moderate", "ttc_onc") | col("moderate", "drac"),
       "family: crossing (PET)": col("moderate", "pet"),
       "family: proximity (ped, bike, side gap)": col("moderate", "ped") | col("moderate", "bike") | col("moderate", "lat_gap")}
BMASK = {"Strict": D.strict, "Moderate": D.moderate, "Lenient": D.lenient, "Moderate − Strict": D.moderate & ~D.strict,
         "Lenient − Moderate": D.lenient & ~D.moderate, "Not critical": ~D.lenient}

# ---------------------------------------------------------------- outcomes
Y = {}
for p, path in cfg["csv"].items():
    r = pd.read_csv(path)
    r = r[r.token != "average"].set_index("token").reindex(D.index)
    ok = r.score.notna()
    nc, dac, ttc = (r[k].astype(float) for k in SAFE)
    Y[(p, "PDMS")] = (100 * r.score.astype(float)).where(ok)
    Y[(p, "safe")] = (100 * ((nc == 1) & (dac == 1) & (ttc == 1)).astype(float)).where(ok)
for p, f in cfg["dumps"].items():
    z = np.load(f)
    m = list(z["metrics"])
    nc, dac, ttc = (z["sim_sub"][..., m.index(k)] for k in SAFE)
    s = (nc == 1) & (dac == 1) & (ttc == 1) & z["scored"]
    i = np.arange(len(z["token"]))
    a = pd.DataFrame(dict(has=s.any(1), ex=s[i, z["chosen"]]), index=z["token"]).reindex(D.index)
    Y[(p, "sel_num")] = (a.has.astype(bool) & ~a.ex.astype(bool)).astype(float) * 100
    Y[(p, "sel_den")] = a.has.astype(bool).astype(float)
PL = list(cfg["csv"])

logs, log_idx = np.unique(D.log_name.values, return_inverse=True)
NL = len(logs)
Wb = np.stack([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(args.B)]).astype(float)


def ratio(num, den, m):
    n = np.bincount(log_idx[m], weights=num[m], minlength=NL)
    d = np.bincount(log_idx[m], weights=den[m], minlength=NL)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n.sum() / d.sum(), (Wb @ n) / (Wb @ d)


# ---------------------------------------------------------------- composition + bins
TIER_OF = {"Strict": "strict", "Moderate": "moderate", "Lenient": "lenient", "Moderate − Strict": "moderate",
           "Lenient − Moderate": "lenient"}
comp = []
for b, m in BMASK.items():
    comp.append(dict(bin=b, n=int(m.sum()), logs=int(D.loc[m, "log_name"].nunique()),
                     **({n: int(D.loc[m, f"{TIER_OF[b]}_{n}"].sum())
                         for n in ("ttc", "drac", "pet", "ped", "bike", "lat_gap") if f"moderate_{n}" in D} if b in TIER_OF else {})))
pd.DataFrame(comp).to_csv(OUT / "composition.csv", index=False)
rows = []
REF = BMASK["Not critical"].values
for p in PL:
    metrics = [("PDMS", Y[(p, "PDMS")], None), ("safe", Y[(p, "safe")], None)]
    if (p, "sel_num") in Y:
        metrics.append(("P(sel*)", Y[(p, "sel_num")], Y[(p, "sel_den")]))
    for name, num, den in metrics:
        ok = num.notna().values
        nv = num.fillna(0).values
        dv = den.fillna(0).values if den is not None else ok.astype(float)
        if den is not None:
            nv = nv / 100.0
        for b, m in BMASK.items():
            mm = m.values & ok
            v, bs = ratio(nv, dv, mm)
            row = dict(bin=b, planner=p, metric=name, n=int(mm.sum()), logs=int(len(np.unique(log_idx[mm]))),
                       value=v * (100 if den is not None else 1))
            if b != "Not critical":
                r0, br = ratio(nv, dv, REF & ok)
                dd = (bs - br) * (100 if den is not None else 1)
                row.update(diff=(v - r0) * (100 if den is not None else 1), lo=np.nanpercentile(dd, 2.5), hi=np.nanpercentile(dd, 97.5))
            rows.append(row)
BN = pd.DataFrame(rows)
BN.to_csv(OUT / "bins.csv", index=False)

# ---------------------------------------------------------------- matched control
pool = D.index[pool_mask.values]
sd = D.loc[pool, ["speed0", "ldens"]].std()


def match(crit_idx):
    used, pairs = set(), []
    cand = D.loc[pool]
    for t in rng.permutation(crit_idx):
        c = D.loc[t]
        g = cand[(cand.city == c.city) & (cand.in_intersection == c.in_intersection)]
        g = g[~g.index.isin(used)]
        d = np.hypot((g.speed0 - c.speed0) / sd.speed0, (g.ldens - c.ldens) / sd.ldens)
        for u in d[d <= args.caliper].nsmallest(args.k).index:
            used.add(u)
            pairs.append((t, u))
    return pd.DataFrame(pairs, columns=["crit", "ctrl"])


def smd(a, b, c):
    x, y = D.loc[a, c].astype(float), D.loc[b, c].astype(float)
    s = np.sqrt((x.var() + y.var()) / 2)
    return (x.mean() - y.mean()) / s if s > 0 else 0.0


SETS = {"strict": D.strict, "moderate": D.moderate, "lenient": D.lenient, "Moderate − Strict": D.moderate & ~D.strict,
        "Lenient − Moderate": D.lenient & ~D.moderate, **FAM}
rows, bal = [], []
for sname, mask in SETS.items():
    crit = D.index[mask.values]
    if len(crit) == 0:
        continue
    pr = match(crit)
    if pr.empty:
        continue
    mc = pr.crit.unique()
    for c in ("speed0", "ldens", "in_intersection", "near_crosswalk"):
        bal.append(dict(set=sname, covariate=c, smd_before=smd(crit, pool, c), smd_after=smd(pr.crit.values, pr.ctrl.values, c)))
    lg = D.loc[mc, "log_name"].values
    ul = np.unique(lg)
    groups = {g: np.flatnonzero(lg == g) for g in ul}
    picks = [np.concatenate([groups[g] for g in rng.choice(ul, len(ul))]) for _ in range(args.B)]
    ctrl_of = pr.groupby("crit").ctrl.apply(list).reindex(mc)
    base = dict(set=sname, n_crit=len(crit), n_matched=len(mc), n_ctrl=len(pr), logs=len(ul))
    for p in PL:
        for metric in ("PDMS", "safe"):
            yc = Y[(p, metric)].reindex(mc).values
            ym = np.array([Y[(p, metric)].reindex(c).mean() for c in ctrl_of])
            d = yc - ym
            bs = [np.nanmean(d[ix]) for ix in picks]
            rows.append(dict(**base, planner=p, metric=metric, crit=np.nanmean(yc), matched=np.nanmean(ym),
                             diff=np.nanmean(d), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    for p in cfg["dumps"]:
        nc_, dc_ = Y[(p, "sel_num")].reindex(mc).values, Y[(p, "sel_den")].reindex(mc).values
        cn = np.array([np.nansum(Y[(p, "sel_num")].reindex(c).values) for c in ctrl_of])
        cd = np.array([np.nansum(Y[(p, "sel_den")].reindex(c).values) for c in ctrl_of])
        rc = lambda ix: np.nansum(nc_[ix]) / max(np.nansum(dc_[ix]), 1)
        rm = lambda ix: cn[ix].sum() / max(cd[ix].sum(), 1)
        al = np.arange(len(mc))
        bs = [rc(ix) - rm(ix) for ix in picks]
        rows.append(dict(**base, planner=p, metric="P(sel*)", crit=rc(al), matched=rm(al), diff=rc(al) - rm(al),
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
MR = pd.DataFrame(rows)
MR.to_csv(OUT / "matched_results.csv", index=False)
pd.DataFrame(bal).to_csv(OUT / "balance.csv", index=False)


# ---------------------------------------------------------------- summary
def cell(v, d, lo, hi):
    if pd.isna(d):
        return f"{v:.1f}"
    s = "**" if (lo > 0 or hi < 0) else ""
    return f"{v:.1f} ({s}{d:+.1f}{s})"


L = [f"# Tier evaluation: {args.dataset}, tiers `{args.tiers}`",
     f"Scenes: {len(D)} ({D.log_name.nunique()} logs/segments)"
     + (", all scored" if args.all_scenes else (", human-feasible" if args.dataset == "waymo" else ""))
     + (f", speed {args.speed[0]}–{args.speed[1]} m/s" if args.speed else "") + (f", universe {args.universe}" if args.universe else "") + f". B = {args.B}. Bold = 95% CI excludes 0.", ""]
cp = pd.DataFrame(comp)
L += ["## Composition", "", "| " + " | ".join(cp.columns) + " |", "|" + "---|" * len(cp.columns)] + \
     ["| " + " | ".join(str(x) for x in r) + " |" for r in cp.fillna("").values.tolist()] + [""]
for metric, title in (("safe", "Strict-safe rate (%)"), ("PDMS", "PDMS"), ("P(sel*)", "Selector error P(sel*) (%)")):
    sub = BN[BN.metric == metric]
    pls = [p for p in PL if p in sub.planner.unique()]
    L += [f"## Bins: {title}, value (difference vs Not critical)", "",
          "| Bin | n (logs) | " + " | ".join(pls) + " |", "|---|---|" + "---|" * len(pls)]
    for b in BINS:
        r0 = sub[(sub.bin == b)]
        nn = r0.iloc[0]
        L.append(f"| {b} | {nn.n} ({nn.logs}) | " + " | ".join(
            cell(*r0[r0.planner == p][["value", "diff", "lo", "hi"]].iloc[0].values) for p in pls) + " |")
    L.append("")
for metric, title in (("safe", "Strict-safe rate (%)"), ("PDMS", "PDMS"), ("P(sel*)", "Selector error (%)")):
    sub = MR[MR.metric == metric]
    pls = [p for p in PL if p in sub.planner.unique()]
    L += [f"## Matched control: {title}, critical vs matched (diff [95% CI])", "",
          "| Set | matched (logs) | " + " | ".join(pls) + " |", "|---|---|" + "---|" * len(pls)]
    for s in SETS:
        r0 = sub[sub.set == s]
        if r0.empty:
            continue
        n0 = r0.iloc[0]
        cells = []
        for p in pls:
            q = r0[r0.planner == p].iloc[0]
            b = "**" if (q.lo > 0 or q.hi < 0) else ""
            cells.append(f"{q.crit:.1f} vs {q.matched:.1f} ({b}{q['diff']:+.1f}{b} [{q.lo:+.1f}, {q.hi:+.1f}])")
        L.append(f"| {s} | {n0.n_matched}/{n0.n_crit} ({n0.logs}) | " + " | ".join(cells) + " |")
    L.append("")
(OUT / "summary.md").write_text("\n".join(L))
print("\n".join(L[:60]))
