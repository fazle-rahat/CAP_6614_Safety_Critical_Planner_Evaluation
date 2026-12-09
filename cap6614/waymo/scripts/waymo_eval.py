"""Waymo evaluation, mirroring the navtest analyses (Cross_paradigm/scripts/v2_eval.py, matched_control.py,
proposal_metrics.py) with the same definitions, on the converted Waymo Perception val scenes.

Scene universe: scenes with a metric cache where the LOGGED HUMAN passes NC, DAC and TTC (human-feasible, 5,255 of
5,415; on navtest the human passes every scene, so every failure there is the planner's). --all-scenes uses all.

Definitions (as on navtest):
  strictly safe        NC = 1 and DAC = 1 and TTC = 1  (strict failure = not strictly safe: NC < 1 or DAC = 0 or TTC = 0)
  proposal failure     strict failure and no strictly safe candidate among the scored candidates
  selection failure    strict failure and >= 1 strictly safe candidate
  oracle-safe coverage share of scenes with >= 1 strictly safe candidate
  P(sel*)              P(executed not safe | a safe candidate exists)
Sets: common = not v2 lenient; v2 strict / moderate / lenient; moderate families: longitudinal (TTC, DRAC),
crossing (PET), proximity (pedestrian, cyclist, side gap).
Matched control: k = 3 per critical scene, exact on city x intersection, nearest on ego speed and log(1 + moving
agents within 20 m), caliper 0.25 SD, without replacement, seed 0 (matched_control.py).
CIs: 95% bootstrap over Waymo segments (B resamples).

  python waymo_eval.py [--B 2000] [--all-scenes]
Outputs: waymo/results/eval/{set_metrics,attribution,matched_results,balance}.csv and summary.md
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[3]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


W = (CAP_ROOT / "waymo")
EXPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val",
        "AutoVLA": "autovla_waymo_val_greedy", "Human": "human_waymo_val_map2"}
DUMPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val"}
SAFE = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--caliper", type=float, default=0.25)
ap.add_argument("--all-scenes", action="store_true")
ap.add_argument("--out", default=str(W / "results/eval"))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- scenes, sets, context
F = pd.read_csv(W / "data/criticality/waymo_val_features_v2.csv")
T = pd.read_csv(W / "data/criticality/waymo_val_tiers_v2.csv").drop(columns="log_name")
CX = pd.read_csv(W / "data/criticality/waymo_val_context.csv")
D = F[["token", "log_name", "speed0", "n_dyn_20m"]].merge(T, on="token").merge(CX, on="token").set_index("token")
cached = pd.read_csv(sorted(glob.glob(str(W / "results/human_waymo_val_map2/*.csv")))[-1])
cached = cached[cached.token != "average"]
D = D.loc[D.index.intersection(cached.token)]
if not args.all_scenes:
    feas = pd.read_csv(W / "data/criticality/waymo_val_human_feasible.csv").token
    D = D.loc[D.index.intersection(feas)]
D["ldens"] = np.log1p(D.n_dyn_20m)
SETS = {
    "common (not lenient)": ~D.lenient.astype(bool),
    "v2 strict": D.strict.astype(bool),
    "v2 moderate": D.moderate.astype(bool),
    "v2 lenient": D.lenient.astype(bool),
    "family: longitudinal (TTC, DRAC)": D.moderate_ttc | D.moderate_ttc_onc | D.moderate_drac,
    "family: crossing (PET)": D.moderate_pet.astype(bool),
    "family: proximity (ped, bike, side gap)": D.moderate_ped | D.moderate_bike | D.moderate_lat_gap,
}
pool = D.index[~D.lenient.astype(bool)]
sd = D.loc[pool, ["speed0", "ldens"]].std()

# ---------------------------------------------------------------- per-scene outcomes
Y, have = {}, []
for p, exp in EXPS.items():
    fs = sorted(glob.glob(str(W / f"results/{exp}/*.csv")))
    if not fs:
        print(f"[skip] {p}: no result CSV in results/{exp}")
        continue
    r = pd.read_csv(fs[-1])
    r = r[r.token != "average"].set_index("token").reindex(D.index)
    nc, dac, ttc = (r[k].astype(float) for k in SAFE)
    Y[(p, "PDMS")] = 100 * r.score.astype(float)
    Y[(p, "safe")] = 100 * ((nc == 1) & (dac == 1) & (ttc == 1)).astype(float).where(r.score.notna())
    have.append(p)
A = {}
for p, dmp in DUMPS.items():
    f = W / "dumps" / f"{dmp}.npz"
    if not f.exists() or p not in have:
        continue
    z = np.load(f)
    m = list(z["metrics"])
    nc, dac, ttc = (z["sim_sub"][..., m.index(k)] for k in SAFE)
    s = (nc == 1) & (dac == 1) & (ttc == 1) & z["scored"]
    i = np.arange(len(z["token"]))
    own = z["own_score"].copy()
    own[~np.isfinite(own)] = -np.inf
    # own rank (1 = the planner's top choice) of the best-ranked strictly safe candidate
    order = np.argsort(-own, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[i[:, None], order] = np.arange(own.shape[1])[None, :] + 1
    best_safe_rank = np.where(s.any(1), np.where(s, rank, 10 ** 6).min(1), np.nan)
    a = pd.DataFrame(dict(has=s.any(1), ex=s[i, z["chosen"]], rank=best_safe_rank,
                          n_safe=s.sum(1), n_scored=z["scored"].sum(1)), index=z["token"]).reindex(D.index)
    A[p] = a
    Y[(p, "sel_num")] = (a.has & ~a.ex).astype(float) * 100
    Y[(p, "sel_den")] = a.has.astype(float)

logs_all = D.log_name


def boot_idx(index):
    lg = D.loc[index, "log_name"].values
    ul = np.unique(lg)
    groups = {g: np.flatnonzero(lg == g) for g in ul}
    return [np.concatenate([groups[g] for g in rng.choice(ul, len(ul))]) for _ in range(args.B)]


def ci(values, picks, fn=np.nanmean):
    bs = [fn(values[ix]) for ix in picks]
    return np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


# ---------------------------------------------------------------- 1. per-set metrics (absolute, and vs common)
rows = []
com = D.index[SETS["common (not lenient)"].values]
for sname, mask in SETS.items():
    idx = D.index[mask.values]
    if len(idx) == 0:
        continue
    picks = boot_idx(idx)
    for p in have:
        for metric in ("PDMS", "safe"):
            v = Y[(p, metric)].reindex(idx).values
            lo, hi = ci(v, picks)
            cm = np.nanmean(Y[(p, metric)].reindex(com).values)
            # drop vs common: bootstrap both sides over their own segments
            pc = boot_idx(com)
            vc = Y[(p, metric)].reindex(com).values
            d_bs = [np.nanmean(v[a]) - np.nanmean(vc[b]) for a, b in zip(picks, pc)]
            rows.append(dict(set=sname, n=len(idx), segments=D.loc[idx, "log_name"].nunique(), planner=p, metric=metric,
                             value=np.nanmean(v), lo=lo, hi=hi, common=cm, diff=np.nanmean(v) - cm,
                             diff_lo=np.nanpercentile(d_bs, 2.5), diff_hi=np.nanpercentile(d_bs, 97.5)))
SM = pd.DataFrame(rows)
SM.to_csv(OUT / "set_metrics.csv", index=False)

# ---------------------------------------------------------------- 2. attribution (candidate planners)
rows = []
for sname, mask in SETS.items():
    idx = D.index[mask.values]
    if len(idx) == 0:
        continue
    picks = boot_idx(idx)
    for p, a in A.items():
        g = a.reindex(idx)
        fail = ~g.ex.astype(bool)
        has = g.has.astype(bool)
        sel = fail & has
        prop = fail & ~has
        num = (has & ~g.ex.astype(bool)).astype(float).values
        den = has.astype(float).values
        psel = num.sum() / max(den.sum(), 1)
        bs = [num[ix].sum() / max(den[ix].sum(), 1) for ix in picks]
        rows.append(dict(set=sname, n=len(idx), planner=p, strict_failures=int(fail.sum()),
                         selection_failures=int(sel.sum()), proposal_failures=int(prop.sum()),
                         selection_share=100 * sel.sum() / max(fail.sum(), 1),
                         oracle_safe_coverage=100 * has.mean(), P_sel=100 * psel,
                         P_sel_lo=100 * np.nanpercentile(bs, 2.5), P_sel_hi=100 * np.nanpercentile(bs, 97.5),
                         median_rank_best_safe_all=float(np.nanmedian(g["rank"][has])) if has.any() else np.nan,
                         median_rank_best_safe_selfail=float(np.nanmedian(g["rank"][sel])) if sel.any() else np.nan))
AT = pd.DataFrame(rows)
AT.to_csv(OUT / "attribution.csv", index=False)


# ---------------------------------------------------------------- 3. matched control
def match(crit_idx):
    used, pairs = set(), []
    cand = D.loc[pool]
    for t in rng.permutation(crit_idx):
        c = D.loc[t]
        g = cand[(cand.city == c.city) & (cand.in_intersection == c.in_intersection)]
        g = g[~g.index.isin(used)]
        d = np.hypot((g.speed0 - c.speed0) / sd.speed0, (g.ldens - c.ldens) / sd.ldens)
        d = d[d <= args.caliper].nsmallest(args.k)
        for u in d.index:
            used.add(u)
            pairs.append((t, u))
    return pd.DataFrame(pairs, columns=["crit", "ctrl"])


def smd(a, b, col):
    x, y = D.loc[a, col].astype(float), D.loc[b, col].astype(float)
    s = np.sqrt((x.var() + y.var()) / 2)
    return (x.mean() - y.mean()) / s if s > 0 else 0.0


rows, bal = [], []
for sname, mask in list(SETS.items())[1:]:
    crit = D.index[mask.values]
    if len(crit) == 0:
        continue
    pr = match(crit)
    if pr.empty:
        continue
    mc = pr.crit.unique()
    for col in ("speed0", "ldens", "in_intersection", "near_crosswalk"):
        bal.append(dict(set=sname, covariate=col, smd_before=smd(crit, pool, col), smd_after=smd(pr.crit.values, pr.ctrl.values, col)))
    lg = D.loc[mc, "log_name"].values
    ul = np.unique(lg)
    groups = {g: np.flatnonzero(lg == g) for g in ul}
    picks = [np.concatenate([groups[g] for g in rng.choice(ul, len(ul))]) for _ in range(args.B)]
    ctrl_of = pr.groupby("crit").ctrl.apply(list).reindex(mc)
    base = dict(set=sname, n_crit=len(crit), n_matched=len(mc), n_ctrl=len(pr), segments=len(ul))
    for p in have:
        for metric in ("PDMS", "safe"):
            yc = Y[(p, metric)].reindex(mc).values
            ym = np.array([Y[(p, metric)].reindex(c).mean() for c in ctrl_of])
            d = yc - ym
            bs = [np.nanmean(d[ix]) for ix in picks]
            rows.append(dict(**base, planner=p, metric=metric, crit=np.nanmean(yc), matched=np.nanmean(ym),
                             diff=np.nanmean(d), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    for p in A:
        nc_ = Y[(p, "sel_num")].reindex(mc).values
        dc_ = Y[(p, "sel_den")].reindex(mc).values
        cn = np.array([np.nansum(Y[(p, "sel_num")].reindex(c).values) for c in ctrl_of])
        cd = np.array([np.nansum(Y[(p, "sel_den")].reindex(c).values) for c in ctrl_of])
        rc = lambda ix: np.nansum(nc_[ix]) / max(np.nansum(dc_[ix]), 1)
        rm = lambda ix: cn[ix].sum() / max(cd[ix].sum(), 1)
        al = np.arange(len(mc))
        bs = [rc(ix) - rm(ix) for ix in picks]
        rows.append(dict(**base, planner=p, metric="P(sel*)", crit=rc(al), matched=rm(al), diff=rc(al) - rm(al),
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
MR, BAL = pd.DataFrame(rows), pd.DataFrame(bal)
MR.to_csv(OUT / "matched_results.csv", index=False)
BAL.to_csv(OUT / "balance.csv", index=False)

# ---------------------------------------------------------------- summary
L = [f"# Waymo evaluation ({'all cached scenes' if args.all_scenes else 'human-feasible scenes'}: {len(D)} scenes, "
     f"{D.log_name.nunique()} segments)", "", f"Planners with results: {', '.join(have)}. CIs: {args.B} bootstrap "
     "resamples over Waymo segments.", ""]
for metric, title in (("PDMS", "PDMS"), ("safe", "Strict safe-scene rate (%)")):
    g = SM[SM.metric == metric]
    L += [f"## {title} by set (value [95% CI]; diff vs common)", "", "| Set | n (segments) | " + " | ".join(have) + " |",
          "|---|---|" + "---|" * len(have)]
    for s_, h in g.groupby("set", sort=False):
        L.append(f"| {s_} | {h.n.iloc[0]} ({h.segments.iloc[0]}) | " + " | ".join(
            f"{r.value:.1f} [{r.lo:.1f}, {r.hi:.1f}]" + ("" if s_.startswith("common") else f" ({r.diff:+.1f})")
            for r in h.itertuples()) + " |")
    L.append("")
if len(AT):
    L += ["## Attribution (strict failures; selection = a strictly safe candidate existed)", "",
          "| Set | Planner | Failures | Selection | Proposal | Oracle-safe coverage % | P(sel*) % [95% CI] | Median own-rank of best safe (sel. failures) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in AT.itertuples():
        L.append(f"| {r.set} | {r.planner} | {r.strict_failures} | {r.selection_failures} | {r.proposal_failures} | "
                 f"{r.oracle_safe_coverage:.1f} | {r.P_sel:.1f} [{r.P_sel_lo:.1f}, {r.P_sel_hi:.1f}] | {r.median_rank_best_safe_selfail} |")
    L.append("")
if len(MR):
    for metric, title in (("PDMS", "PDMS"), ("safe", "Strict safe-scene rate (%)"), ("P(sel*)", "Selector error P(not safe | safe candidate) (%)")):
        g = MR[MR.metric == metric]
        if g.empty:
            continue
        pl = list(g.planner.unique())
        L += [f"## Matched control, {title}: critical vs matched common (diff [95% CI])", "",
              "| Set | matched (segments) | " + " | ".join(pl) + " |", "|---|---|" + "---|" * len(pl)]
        for s_, h in g.groupby("set", sort=False):
            L.append(f"| {s_} | {h.n_matched.iloc[0]}/{h.n_crit.iloc[0]} ({h.segments.iloc[0]}) | " + " | ".join(
                f"{r.crit:.1f} vs {r.matched:.1f} ({r.diff:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}])" for r in h.itertuples()) + " |")
        L.append("")
    L += ["## Covariate balance (standardised mean difference)", "", "| Set | Covariate | Before | After |", "|---|---|---|---|"]
    for r in BAL.itertuples():
        L.append(f"| {r.set} | {r.covariate} | {r.smd_before:+.2f} | {r.smd_after:+.2f} |")
(OUT / "summary.md").write_text("\n".join(L))
print("\n".join(L))
