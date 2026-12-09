"""Matched common-scene control (proposal Sec. IV): is a critical-scene effect due to criticality, or only to the
critical scenes being faster / busier / at intersections / in a particular city?

Matching: every critical scene gets k common scenes, exact on city and intersection status, nearest on standardised
ego speed at t0 and log(1 + moving agents within 20 m); without replacement within one critical set; caliper 0.25 SD.
Common pool = scenes in neither v1-critical nor the v2 lenient tier.
Sets: v1 critical, v2 moderate, v2 lenient, and the moderate-tier criterion families
(longitudinal = TTC or DRAC, crossing = PET, proximity = pedestrian, cyclist or sideways gap).

Reported: covariate balance (standardised mean difference) before / after matching; PDMS and strict safe-scene rate,
critical minus matched-common [95% CI]; selector error P(not safe | safe candidate) for the candidate-scoring planners.
CIs: bootstrap over the logs of the critical scenes; each critical scene carries its matched controls.

  python matched_control.py [--k 3] [--B 2000]
"""
import argparse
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


X = XP_ROOT
C = CAP_ROOT
OUT = X / "results/matched_control_bins"
CSV = {
    "Drive-JEPA": latest_csv(X / "results/drivejepa_navtest"),
    "WoTE": latest_csv(X / "results/wote_navtest"),
    "DiffusionDrive": latest_csv(X / "results/diffusiondrive_navtest"),
    "AutoVLA": latest_csv(X / "results/autovla_navtest_greedy"),
    "Human": latest_csv(XP_ROOT / "results/human_navtest"),
}
DUMPS = {"Drive-JEPA": "drivejepa_navtest", "WoTE": "wote_navtest", "DiffusionDrive": "diffusiondrive_navtest"}

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--caliper", type=float, default=0.25)
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

F = pd.read_csv(C / "data/criticality/navtest_features_v2.csv")
D = (F[["token", "log_name", "speed0", "n_dyn_20m", "command"]]
     .merge(pd.read_csv(C / "data/criticality/navtest_context.csv"), on="token")
     .merge(pd.read_csv(C / "data/criticality/navtest_tiers_v2.csv").drop(columns="log_name"), on="token")
     .merge(pd.read_csv(C / "data/criticality/navtest_criticality.csv")[["token", "critical"]], on="token")
     .set_index("token"))
D["ldens"] = np.log1p(D.n_dyn_20m)
pool = D.index[~(D.critical.astype(bool) | D.lenient.astype(bool))]
SETS = {
    "v1 critical": D.critical.astype(bool),
    "v2 moderate": D.moderate.astype(bool),
    "v2 lenient": D.lenient.astype(bool),
    "family: longitudinal (TTC, DRAC)": D.moderate_ttc | D.moderate_ttc_onc | D.moderate_drac,
    "family: crossing (PET)": D.moderate_pet.astype(bool),
    "family: proximity (ped, bike, side gap)": D.moderate_ped | D.moderate_bike | D.moderate_lat_gap,
    # bins of the presentation table (appended last so the earlier sets keep their random draws)
    "bin: Strict": D.strict.astype(bool),
    "bin: Moderate - Strict": D.moderate.astype(bool) & ~D.strict.astype(bool),
    "bin: Lenient - Moderate": D.lenient.astype(bool) & ~D.moderate.astype(bool),
}
sd = D.loc[pool, ["speed0", "ldens"]].std()

# per-scene outcomes
Y = {}
for p, path in CSV.items():
    r = pd.read_csv(path); r = r[r.token != "average"].set_index("token").reindex(D.index)
    nc, dac, ttc = (r[k].astype(float) for k in ("no_at_fault_collisions", "drivable_area_compliance",
                                                 "time_to_collision_within_bound"))
    Y[(p, "PDMS")] = 100 * r.score.astype(float)
    Y[(p, "safe")] = 100 * ((nc == 1) & (dac == 1) & (ttc == 1)).astype(float)
for p, dmp in DUMPS.items():
    z = np.load(X / "dumps" / f"{dmp}.npz"); m = list(z["metrics"])
    nc, dac, ttc = (z["sim_sub"][..., m.index(k)] for k in ("no_at_fault_collisions", "drivable_area_compliance",
                                                            "time_to_collision_within_bound"))
    s = (nc == 1) & (dac == 1) & (ttc == 1) & z["scored"]
    i = np.arange(len(z["token"]))
    a = pd.DataFrame(dict(has=s.any(1), ex=s[i, z["chosen"]]), index=z["token"]).reindex(D.index)
    Y[(p, "sel_num")] = (a.has & ~a.ex).astype(float) * 100
    Y[(p, "sel_den")] = a.has.astype(float)


def match(crit_idx):
    """Greedy k-NN without replacement, exact on city x intersection, caliper on standardised distance."""
    used, pairs = set(), []
    cand = D.loc[pool]
    for t in rng.permutation(crit_idx):
        c = D.loc[t]
        g = cand[(cand.city == c.city) & (cand.in_intersection == c.in_intersection)]
        g = g[~g.index.isin(used)]
        d = np.hypot((g.speed0 - c.speed0) / sd.speed0, (g.ldens - c.ldens) / sd.ldens)
        d = d[d <= args.caliper].nsmallest(args.k)
        for u in d.index:
            used.add(u); pairs.append((t, u))
    return pd.DataFrame(pairs, columns=["crit", "ctrl"])


def smd(a, b, col):
    x, y = D.loc[a, col].astype(float), D.loc[b, col].astype(float)
    s = np.sqrt((x.var() + y.var()) / 2)
    return (x.mean() - y.mean()) / s if s > 0 else 0.0


rows, bal = [], []
for sname, mask in SETS.items():
    crit = D.index[mask.values]
    pr = match(crit)
    matched_crit = pr.crit.unique()
    for col in ("speed0", "ldens", "in_intersection", "near_crosswalk"):
        bal.append(dict(set=sname, covariate=col, smd_before=smd(crit, pool, col),
                        smd_after=smd(pr.crit.values, pr.ctrl.values, col)))
    for city in sorted(D.city.unique()):
        bal.append(dict(set=sname, covariate=f"city={city}",
                        smd_before=D.loc[crit, "city"].eq(city).mean() - D.loc[pool, "city"].eq(city).mean(),
                        smd_after=D.loc[pr.crit.values, "city"].eq(city).mean() - D.loc[pr.ctrl.values, "city"].eq(city).mean()))
    # per critical scene: its outcome and the mean of its controls
    logs = D.loc[matched_crit, "log_name"]
    ulogs = logs.unique()
    groups = {g: np.flatnonzero(logs.values == g) for g in ulogs}
    picks = [np.concatenate([groups[g] for g in rng.choice(ulogs, len(ulogs))]) for _ in range(args.B)]
    ctrl_of = pr.groupby("crit").ctrl.apply(list).reindex(matched_crit)

    def contrast(key):
        yc = Y[key].reindex(matched_crit).values
        ym = np.array([Y[key].reindex(c).mean() for c in ctrl_of])
        return yc, ym

    base = dict(set=sname, n_crit=len(crit), n_matched=len(matched_crit), n_ctrl=len(pr))
    for p in CSV:
        for metric in ("PDMS", "safe"):
            yc, ym = contrast((p, metric))
            ok = ~np.isnan(yc) & ~np.isnan(ym)
            d = yc - ym
            bs = [np.nanmean(d[ix]) for ix in picks]
            rows.append(dict(**base, planner=p, metric=metric, crit=np.nanmean(yc), matched=np.nanmean(ym),
                             diff=np.nanmean(d[ok]), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    for p in DUMPS:
        nc_, nm_ = contrast((p, "sel_num")); dc_, dm_ = contrast((p, "sel_den"))
        # ratio estimator: P(sel*) = sum(num) / sum(den); num already 0 where den == 0
        rc = lambda ix: np.nansum(nc_[ix] * 1.0) / max(np.nansum(dc_[ix]), 1)
        # controls: average the control-level indicators (each control weighted 1/k within its critical scene)
        ctrl_num = np.array([np.nansum(Y[(p, "sel_num")].reindex(c).values) for c in ctrl_of])
        ctrl_den = np.array([np.nansum(Y[(p, "sel_den")].reindex(c).values) for c in ctrl_of])
        rm = lambda ix: ctrl_num[ix].sum() / max(ctrl_den[ix].sum(), 1)
        allix = np.arange(len(matched_crit))
        bs = [rc(ix) - rm(ix) for ix in picks]
        rows.append(dict(**base, planner=p, metric="P(sel*)", crit=rc(allix), matched=rm(allix), diff=rc(allix) - rm(allix),
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    print(f"{sname}: {len(matched_crit)}/{len(crit)} critical scenes matched with {len(pr)} controls", flush=True)

res, bal = pd.DataFrame(rows), pd.DataFrame(bal)
res.to_csv(OUT / "matched_results.csv", index=False)
bal.to_csv(OUT / "balance.csv", index=False)
L = ["# Matched common-scene control", "",
     f"k = {args.k} controls per critical scene; exact on city and intersection; nearest on ego speed and log density; "
     f"caliper {args.caliper} SD. CIs: {args.B} bootstrap resamples over critical-scene logs.", "",
     "## Balance (standardised mean difference; city rows are share differences)", "",
     "| Set | Covariate | Before | After |", "|---|---|---|---|"]
for r in bal.itertuples():
    L.append(f"| {r.set} | {r.covariate} | {r.smd_before:+.2f} | {r.smd_after:+.2f} |")
for metric, title in (("PDMS", "PDMS"), ("safe", "Strict safe-scene rate (%)"), ("P(sel*)", "Selector error P(not safe | safe candidate) (%)")):
    L += ["", f"## {title}: critical vs matched common (diff [95% CI])", "",
          "| Set | n matched | " + " | ".join(res[res.metric == metric].planner.unique()) + " |",
          "|---|---|" + "---|" * res[res.metric == metric].planner.nunique()]
    for s_, g in res[res.metric == metric].groupby("set", sort=False):
        L.append(f"| {s_} | {g.n_matched.iloc[0]} | " + " | ".join(
            f"{r.crit:.1f} vs {r.matched:.1f} ({r.diff:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}])" for r in g.itertuples()) + " |")
(OUT / "summary.md").write_text("\n".join(L))
print("\n".join(L))
