"""Evaluate planners on the FROZEN v2 critical tiers, the published-value threshold sweep, and the maximum-yield
(planner-tuned) threshold set. CPU only: re-splits existing official per-scene NAVSIM CSVs and candidate dumps.

Inputs
  features / tiers   CAP_6614_project/data/criticality/navtest_features_v2.csv, navtest_tiers_v2.csv (frozen 25 Nov)
  per-scene PDMS     official run_pdm_score CSVs of Drive-JEPA, WoTE, DiffusionDrive, AutoVLA (greedy), Human (logged)
  candidate dumps    Cross_paradigm/dumps/*.npz (attribution: P(not safe | safe candidate exists))

Statistics: 95% CIs by bootstrap over navtest logs (B resamples; scenes within a log are correlated).
  drop   = PDMS(subset) - PDMS(rest of navtest)
  p_sel* = P(executed not safe | a safe candidate exists), safe = NC = DAC = TTC = 1

Outputs: Cross_paradigm/results/v2_eval/{tiers,sweep,maxyield_grid,maxyield_selected}.csv and summary.md

  python v2_eval.py [--B 2000]
"""
import argparse
import itertools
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
OUT = X / "results/v2_eval"
CSV = {
    "Drive-JEPA": latest_csv(X / "results/drivejepa_navtest"),
    "WoTE": latest_csv(X / "results/wote_navtest"),
    "DiffusionDrive": latest_csv(X / "results/diffusiondrive_navtest"),
    "AutoVLA": latest_csv(X / "results/autovla_navtest_greedy"),
    "Human": latest_csv(XP_ROOT / "results/human_navtest"),
}
PLANNERS = ["Drive-JEPA", "WoTE", "DiffusionDrive", "AutoVLA"]
DUMPS = {"Drive-JEPA": "drivejepa_navtest", "WoTE": "wote_navtest", "DiffusionDrive": "diffusiondrive_navtest"}
# published sweep values (data/criticality/threshold_sources.csv); moderate value first is NOT implied
SWEEP = {
    "ttc": ("ttc3_min", "<", [1.0, 1.22, 1.5, 2.0, 3.0]),
    "pet": ("pet_min", "<", [1.0, 1.5, 2.0]),
    "drac": ("drac_max", ">", [3.35, 3.4, 3.5, 5.0, 6.0]),
    "lat_gap": ("lat_gap_min", "<", [0.5]),
    "ped": ("ped_min", "<", [1.0, 1.5]),
    "bike": ("bike_min", "<", [0.91, 1.0, 1.5, 2.0]),
}
MODERATE = {"ttc": 1.5, "pet": 1.5, "drac": 3.4, "lat_gap": 0.5, "ped": 1.0, "bike": 1.5}
CONTEXT = {"brake": ("decel_ax_near", [2.94, 3.4, 4.41]), "swerve": ("lat_acc_near", [4.9, 6.9])}

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- data
F = pd.read_csv(C / "data/criticality/navtest_features_v2.csv")
T = pd.read_csv(C / "data/criticality/navtest_tiers_v2.csv")
V1 = pd.read_csv(C / "data/criticality/navtest_criticality.csv")[["token", "critical"]]
D = F.merge(T.drop(columns="log_name"), on="token").merge(V1, on="token")
N = len(D)
logs, log_idx = np.unique(D.log_name, return_inverse=True)
L = len(logs)
score, safe, fail, valid = {}, {}, {}, {}
for p, path in CSV.items():
    r = pd.read_csv(path)
    r = r[r.token != "average"].set_index("token").reindex(D.token)
    ok = (r["valid"].astype(str) == "True").values
    valid[p] = ok
    score[p] = np.where(ok, r["score"].astype(float).values, np.nan)
    nc, dac, ttc = (r[k].astype(float).values for k in
                    ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"))
    safe[p] = np.where(ok, (nc == 1) & (dac == 1) & (ttc == 1), np.nan)
    fail[p] = np.where(ok, (nc == 0) | (dac == 0) | (score[p] < 0.5), np.nan)
    print(f"{p:15s} valid {ok.sum()}/{N}  navtest PDMS {100 * np.nanmean(score[p]):.2f}")
# attribution arrays: has a safe candidate / executed safe
att = {}
for p, dmp in DUMPS.items():
    z = np.load(X / "dumps" / f"{dmp}.npz")
    m = list(z["metrics"])
    nc, dac, ttc = (z["sim_sub"][..., m.index(k)] for k in
                    ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"))
    s = (nc == 1) & (dac == 1) & (ttc == 1) & z["scored"]
    i = np.arange(len(z["token"]))
    a = pd.DataFrame(dict(token=z["token"], has=s.any(1), ex=s[i, z["chosen"]])).set_index("token").reindex(D.token)
    att[p] = (a.has.values.astype(bool), a.ex.values.astype(bool))

W = np.stack([np.bincount(rng.integers(0, L, L), minlength=L) for _ in range(args.B)]).astype(float)  # (B, L)


def logsum(v, m):
    """Per-log sum of v over mask m (NaN ignored) and per-log count."""
    ok = m & ~np.isnan(v)
    return (np.bincount(log_idx[ok], weights=v[ok], minlength=L), np.bincount(log_idx[ok], minlength=L).astype(float))


def mean_ci(v, m):
    s, n = logsum(v, m)
    point = s.sum() / n.sum() if n.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ s) / (W @ n)
    return point, bs


def diff_ci(v, m):
    a, ba = mean_ci(v, m); b, bb = mean_ci(v, ~m)
    d = ba - bb
    return 100 * (a - b), 100 * np.nanpercentile(d, 2.5), 100 * np.nanpercentile(d, 97.5)


def evaluate(name, m, extra=None):
    rows = []
    for p in CSV:
        sub, rest = mean_ci(score[p], m)[0], mean_ci(score[p], ~m)[0]
        d, lo, hi = diff_ci(score[p], m)
        r = dict(set=name, planner=p, n=int(m.sum()), PDMS=100 * sub, PDMS_rest=100 * rest, delta=d, delta_lo=lo,
                 delta_hi=hi, safe_rate=100 * np.nanmean(safe[p][m]), fail_rate=100 * np.nanmean(fail[p][m]))
        if p in att:
            has, ex = att[p]
            num = (has & ~ex).astype(float)
            pa, ba = mean_ci(np.where(has, num, np.nan), m)
            pb, bb = mean_ci(np.where(has, num, np.nan), ~m)
            dd = 100 * (ba - bb)
            r.update(p_sel=100 * pa, p_sel_rest=100 * pb, p_sel_diff=100 * (pa - pb),
                     p_sel_diff_lo=np.nanpercentile(dd, 2.5), p_sel_diff_hi=np.nanpercentile(dd, 97.5))
        r.update(extra or {})
        rows.append(r)
    return rows


def crit_mask(c, v):
    col, op, _ = SWEEP[c]
    x = D[col].astype(float).values
    f = (x < v) if op == "<" else (x > v)
    if c == "ttc":
        f &= D.ttc3_relation.fillna("").values != "oncoming"
    return f


def tier_mask(vals):
    m = np.zeros(N, bool)
    for c, v in vals.items():
        if v is not None:
            m |= crit_mask(c, v)
    m |= (D.ttc3_min.values < 1.0) & (D.ttc3_relation.fillna("").values == "oncoming")   # artifact rule, all tiers
    return m


# ---------------------------------------------------------------- 1. tiers
rows = []
for t in ("strict", "moderate", "lenient"):
    rows += evaluate(t, D[t].values.astype(bool))
rows += evaluate("v1 (295)", D.critical.values.astype(bool))
rows += evaluate("moderate without lat_gap", tier_mask({**MODERATE, "lat_gap": None}))
assert (tier_mask(MODERATE) == D.moderate.values).all(), "moderate tier does not match frozen labels"
tiers = pd.DataFrame(rows)
tiers.to_csv(OUT / "tiers.csv", index=False)

# ---------------------------------------------------------------- 2. sweep (published values)
rows = []
for c, (_, _, vals) in SWEEP.items():
    for v in vals:
        rows += evaluate(f"{c}={v} alone", crit_mask(c, v), dict(criterion=c, value=v, mode="alone"))
        rows += evaluate(f"moderate, {c}={v}", tier_mask({**MODERATE, c: v}), dict(criterion=c, value=v, mode="in moderate"))
    rows += evaluate(f"moderate, {c} off", tier_mask({**MODERATE, c: None}), dict(criterion=c, value=np.nan, mode="off"))
sweep = pd.DataFrame(rows)
sweep.to_csv(OUT / "sweep.csv", index=False)
ctx = [dict(feature=k, value=v, n=int((D[col].values > v).sum())) for k, (col, vs) in CONTEXT.items() for v in vs]

# ---------------------------------------------------------------- 3. maximum-yield search (planner-tuned)
opts = {c: [None] + vals for c, (_, _, vals) in SWEEP.items()}
masks = {(c, v): (crit_mask(c, v) if v is not None else np.zeros(N, bool)) for c in opts for v in opts[c]}
onc = (D.ttc3_min.values < 1.0) & (D.ttc3_relation.fillna("").values == "oncoming")
combos = [dict(zip(opts, vs)) for vs in itertools.product(*opts.values())]
combos = [cb for cb in combos if any(v is not None for v in cb.values())]
M = np.stack([np.logical_or.reduce([masks[(c, v)] for c, v in cb.items()]) | onc for cb in combos])  # (K, N)
S = np.stack([np.nan_to_num(score[p]) for p in PLANNERS], 1)        # (N, P); all valid for these 4 planners
assert all(valid[p].all() for p in PLANNERS)


def grid_stats(scene_sel, planners):
    """Per combo: n, mean subset PDMS, mean rest PDMS (per planner) within the scene selection."""
    Ms = M[:, scene_sel].astype(np.float32)
    Ss = S[scene_sel][:, [PLANNERS.index(p) for p in planners]]
    n = Ms.sum(1)
    tot = Ss.sum(0)
    sub = (Ms @ Ss) / np.maximum(n, 1)[:, None]
    rest = (tot[None] - Ms @ Ss) / np.maximum(scene_sel.sum() - n, 1)[:, None]
    return n, sub, rest


def objective(n, sub, rest):                                          # total PDMS deficit, mean over planners
    return (n[:, None] * (rest - sub)).mean(1)


allsel = np.ones(N, bool)
n, sub, rest = grid_stats(allsel, PLANNERS)
obj = objective(n, sub, rest)
grid = pd.DataFrame([{**{k: (np.nan if v is None else v) for k, v in cb.items()}} for cb in combos])
grid["n"] = n.astype(int); grid["PDMS_mean"] = 100 * sub.mean(1); grid["drop_mean"] = 100 * (sub - rest).mean(1)
grid["deficit"] = 100 * obj
# Pareto front: no other combo with >= n and <= PDMS (one strictly better)
order = np.lexsort((grid.PDMS_mean.values, -grid.n.values))
front, best = [], np.inf
for k in order:
    if grid.PDMS_mean.values[k] < best - 1e-9:
        front.append(k); best = grid.PDMS_mean.values[k]
grid["pareto"] = False; grid.loc[front, "pareto"] = True
grid.to_csv(OUT / "maxyield_grid.csv", index=False)
k_best = int(np.argmax(obj))
sel = {c: combos[k_best][c] for c in opts}

# held-out checks: (i) select on half the logs, evaluate on the other half; (ii) leave one planner out
half = np.zeros(L, bool); half[rng.permutation(L)[: L // 2]] = True
hold = []
for name, a_sel, b_sel in (("logs A -> B", half[log_idx], ~half[log_idx]), ("logs B -> A", ~half[log_idx], half[log_idx])):
    kA = int(np.argmax(objective(*grid_stats(a_sel, PLANNERS))))
    nB, sB, rB = grid_stats(b_sel, PLANNERS)
    nA, sA, rA = grid_stats(a_sel, PLANNERS)
    hold.append(dict(check=name, combo=str({c: combos[kA][c] for c in opts}), n_select=int(nA[kA]), n_eval=int(nB[kA]),
                     drop_select=100 * (sA[kA] - rA[kA]).mean(), drop_eval=100 * (sB[kA] - rB[kA]).mean(),
                     same_as_full=kA == k_best))
for p in PLANNERS:
    others = [q for q in PLANNERS if q != p]
    k = int(np.argmax(objective(*grid_stats(allsel, others))))
    n1, s1, r1 = grid_stats(allsel, [p])
    hold.append(dict(check=f"leave out {p}", combo=str({c: combos[k][c] for c in opts}), n_select=int(n[k]),
                     n_eval=int(n1[k]), drop_select=100 * (sub[k] - rest[k])[[PLANNERS.index(q) for q in others]].mean(),
                     drop_eval=100 * (s1[k] - r1[k])[0], same_as_full=k == k_best))
hold = pd.DataFrame(hold)
mx = pd.DataFrame(evaluate("max-yield", M[k_best], {"combo": str(sel)}))
mx.to_csv(OUT / "maxyield_selected.csv", index=False)
hold.to_csv(OUT / "maxyield_heldout.csv", index=False)

# ---------------------------------------------------------------- summary
fmt = lambda r: f"{r.PDMS:.2f} ({r.delta:+.2f} [{r.delta_lo:+.2f}, {r.delta_hi:+.2f}])"
lines = ["# v2 evaluation summary", "", f"B = {args.B} log-bootstrap resamples; drop = subset PDMS - rest of navtest.", ""]
def table(df, sets):
    out = ["| Set | n | " + " | ".join(CSV) + " |", "|---|---|" + "---|" * len(CSV)]
    for s_ in sets:
        g = df[df.set == s_].set_index("planner")
        out.append(f"| {s_} | {int(g.n.iloc[0])} | " + " | ".join(fmt(g.loc[p]) for p in CSV) + " |")
    return out
lines += ["## Tiers: PDMS (drop [95% CI])", ""] + table(tiers, tiers.set.unique()) + [""]
lines += ["## Selector error P(not safe | safe candidate exists): subset vs rest (diff [CI])", "",
          "| Set | " + " | ".join(DUMPS) + " |", "|---|" + "---|" * len(DUMPS)]
for s_ in tiers.set.unique():
    g = tiers[tiers.set == s_].set_index("planner")
    lines.append(f"| {s_} | " + " | ".join(f"{g.loc[p].p_sel:.1f} vs {g.loc[p].p_sel_rest:.1f} ({g.loc[p].p_sel_diff:+.1f} "
                                           f"[{g.loc[p].p_sel_diff_lo:+.1f}, {g.loc[p].p_sel_diff_hi:+.1f}])" for p in DUMPS) + " |")
lines += ["", "## Sweep (published values): mean planner drop, criterion varied inside the moderate tier", "",
          "| Criterion | Value | n | Mean drop (4 planners) | Human drop |", "|---|---|---|---|---|"]
for (c, v, mode), g in sweep[sweep["mode"] != "alone"].groupby(["criterion", "value", "mode"], dropna=False, sort=False):
    g = g.set_index("planner")
    lines.append(f"| {c} | {'off' if mode == 'off' else v} | {int(g.n.iloc[0])} | {g.loc[PLANNERS].delta.mean():+.2f} | {g.loc['Human'].delta:+.2f} |")
lines += ["", "## Sweep: each criterion alone", "", "| Criterion | Value | n | Mean drop (4 planners) |", "|---|---|---|---|"]
for (c, v), g in sweep[sweep["mode"] == "alone"].groupby(["criterion", "value"], sort=False):
    g = g.set_index("planner")
    lines.append(f"| {c} | {v} | {int(g.n.iloc[0])} | {g.loc[PLANNERS].delta.mean():+.2f} |")
lines += ["", "Context features at published values (not flags): " + ", ".join(f"{r['feature']}>{r['value']}: {r['n']}" for r in ctx), ""]
lines += ["## Maximum-yield set (planner-tuned)", "", f"Search: {len(combos)} combinations of published values (+ off). "
          "Objective: total PDMS deficit n x (rest - subset), mean over the 4 planners.", "", f"Selected: `{sel}`", ""]
lines += table(mx, ["max-yield"]) + ["", "Held-out checks:", "", "\n".join(["| Check | Selected thresholds | n (select) | n (eval) | Drop (select) | Drop (eval) | Same as full |", "|---|---|---|---|---|---|---|"] + [f"| {r.check} | `{r.combo}` | {r.n_select} | {r.n_eval} | {r.drop_select:+.2f} | {r.drop_eval:+.2f} | {r.same_as_full} |" for r in hold.itertuples()]), ""]
fr = grid[grid.pareto].sort_values("n")
lines += [f"Pareto front (n vs mean planner PDMS): {len(fr)} points; see maxyield_grid.csv.", ""]
(OUT / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
