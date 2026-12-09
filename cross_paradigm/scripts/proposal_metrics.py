"""Proposal-specified metrics (CAP 6614 proposal, Sec. III-IV) that were missing, plus equal-size candidate subsampling.

Task 1 (per planner, per scene set, common vs critical):
  strict failure (executed)  NC < 1 or DAC = 0 or TTC = 0          (proposal definition; NC = 0.5 counts as failure)
  strictly safe candidate    NC = 1 and DAC = 1 and TTC = 1
  proposal failure           strict failure and no strictly safe candidate
  selection failure          strict failure and >= 1 strictly safe candidate
  oracle-safe coverage       share of scenes with >= 1 strictly safe candidate
  P(sel*)                    selection failures / scenes with a safe candidate
  low-PDMS failure           NC = 0 or DAC = 0 or PDMS < 0.5 (pilot rule), compared side by side with strict failure
  learned rank of the oracle-safe set   rank (by the planner's OWN score, 1 = its top choice, ties share) of the
                             best-ranked strictly safe candidate; reported for all scenes with a safe candidate and
                             for selection failures
Task 2 (equal-size candidate subsampling): the same quantities with every planner limited to K candidates, either its
  own top-K (by own score) or K random candidates that always include the executed one (R repeats).

Sets: common = not v1-critical and not v2-lenient; v1 critical (295); v2 moderate (302); v2 lenient (636).
95% CIs: bootstrap over navtest logs (B resamples).

  python proposal_metrics.py [--B 2000]
"""
import argparse
import glob
import json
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
OUT = X / "results/proposal_metrics"
METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "time_to_collision_within_bound", "ego_progress", "comfort"]

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--R", type=int, default=20, help="random-subsample repeats")
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# --------------------------------------------------------------- scene sets
T = pd.read_csv(C / "data/criticality/navtest_tiers_v2.csv")
V1 = pd.read_csv(C / "data/criticality/navtest_criticality.csv")[["token", "critical"]]
S = T[["token", "log_name", "moderate", "lenient"]].merge(V1, on="token").set_index("token")
SETS = {"v1 critical": S.critical.astype(bool), "v2 moderate": S.moderate.astype(bool), "v2 lenient": S.lenient.astype(bool)}
COMMON = ~(S.critical.astype(bool) | S.lenient.astype(bool))


def load_npz(name):
    z = np.load(X / "dumps" / f"{name}.npz")
    return dict(token=z["token"], own=z["own_score"], chosen=z["chosen"], sub=z["sim_sub"], fin=z["sim_final"],
                scored=z["scored"])


def load_old_wote():
    """Older WoTE dump on the 295 v1-critical scenes: all 256 candidates scored; own score = pred_pdms."""
    rows = [json.loads(l) for f in sorted(glob.glob(str(C / "results/wote_navtest_critical/proposals/*.jsonl")))
            for l in open(f)]
    rows = list({r["token"]: r for r in rows}.values())
    n, k = len(rows), 256
    own, fin = np.full((n, k), -np.inf), np.full((n, k), np.nan)
    sub = np.full((n, k, len(METRICS)), np.nan)
    for i, r in enumerate(rows):
        own[i] = r["pred_pdms"]
        for j, t in enumerate(r["true"]):
            fin[i, j] = t["score"]; sub[i, j] = [t[m] for m in METRICS]
    return dict(token=np.array([r["token"] for r in rows]), own=own, chosen=np.array([r["selected_idx"] for r in rows]),
                sub=sub, fin=fin, scored=~np.isnan(fin))


RUNS = {
    "Drive-JEPA (32)": load_npz("drivejepa_navtest"),
    "WoTE (top-32 of 256)": load_npz("wote_navtest"),
    "DiffusionDrive (20)": load_npz("diffusiondrive_navtest"),
    "WoTE (256, 2k subset)": load_npz("wote_navtest_sub2k_all256"),
    "WoTE (256, v1-critical only)": load_old_wote(),
}


def scene_arrays(d, keep=None):
    """Per-scene quantities; keep (N,K) bool restricts the candidate set (executed must be kept)."""
    sc = d["scored"] if keep is None else d["scored"] & keep
    nc, dac, ttc = (d["sub"][..., METRICS.index(m)] for m in
                    ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"))
    safe_c = (nc == 1) & (dac == 1) & (ttc == 1) & sc
    i = np.arange(len(d["token"])); ch = d["chosen"]
    assert sc[i, ch].all(), "executed candidate missing from the candidate set"
    ex_nc, ex_dac, ex_ttc, ex_pdms = nc[i, ch], dac[i, ch], ttc[i, ch], d["fin"][i, ch]
    own = np.where(sc, d["own"], -np.inf)
    best_safe_own = np.where(safe_c, own, -np.inf).max(1)
    rank = 1 + (own > best_safe_own[:, None]).sum(1)                         # learned rank of best safe candidate
    return pd.DataFrame(dict(
        strict_fail=(ex_nc < 1) | (ex_dac == 0) | (ex_ttc == 0),
        low_fail=(ex_nc == 0) | (ex_dac == 0) | (ex_pdms < 0.5),
        has_safe=safe_c.any(1), rank=np.where(safe_c.any(1), rank, np.nan), K=sc.sum(1)), index=d["token"])


def stats(df):
    n = len(df); f = df.strict_fail; h = df.has_safe
    sel, prop = f & h, f & ~h
    lf = df.low_fail
    r_all, r_sel = df["rank"][h], df["rank"][sel]
    return dict(n=n, strict_fail=int(f.sum()), strict_fail_rate=100 * f.mean(), proposal=int(prop.sum()),
                selection=int(sel.sum()), sel_share=100 * sel.sum() / f.sum() if f.sum() else np.nan,
                coverage=100 * h.mean(), p_sel=100 * sel.sum() / h.sum() if h.sum() else np.nan,
                low_fail=int(lf.sum()), both=int((f & lf).sum()), strict_only=int((f & ~lf).sum()),
                low_only=int((~f & lf).sum()), rank_med_all=r_all.median(), rank1_all=100 * (r_all == 1).mean(),
                rank_med_sel=r_sel.median() if len(r_sel) else np.nan,
                rank_le3_sel=100 * (r_sel <= 3).mean() if len(r_sel) else np.nan, K_mean=df.K.mean())


BOOT = ["strict_fail_rate", "coverage", "p_sel", "sel_share"]


def boot(df_c, df_k):
    """Log bootstrap of critical - common differences for BOOT keys."""
    logs = np.union1d(S.log_name[df_c.index].unique(), S.log_name[df_k.index].unique())
    gc = {g: v.index for g, v in df_c.groupby(S.log_name[df_c.index].values)}
    gk = {g: v.index for g, v in df_k.groupby(S.log_name[df_k.index].values)}
    out = {k: [] for k in BOOT}
    for _ in range(args.B):
        pick = rng.choice(logs, len(logs))
        a = df_c.loc[np.concatenate([gc[g] for g in pick if g in gc])]
        b = df_k.loc[np.concatenate([gk[g] for g in pick if g in gk])]
        sa, sb = stats(a), stats(b)
        for k in BOOT:
            out[k].append(sa[k] - sb[k])
    return {f"{k}_diff_lo": np.nanpercentile(v, 2.5) for k, v in out.items()} | \
           {f"{k}_diff_hi": np.nanpercentile(v, 97.5) for k, v in out.items()}


def evaluate(run, df, label=""):
    rows = []
    com = df[df.index.isin(S.index[COMMON])]
    if len(com):
        rows.append(dict(run=run, variant=label, set="common", **stats(com)))
    for sname, m in SETS.items():
        crit = df[df.index.isin(S.index[m])]
        if len(crit) < 10:
            continue
        r = dict(run=run, variant=label, set=sname, **stats(crit))
        if len(com) and args.B:
            r.update(boot(crit, com))
            sc_ = stats(com)
            r.update({f"{k}_diff": r[k] - sc_[k] for k in BOOT})
        rows.append(r)
    return rows


# --------------------------------------------------------------- Task 1
rows = []
for run, d in RUNS.items():
    rows += evaluate(run, scene_arrays(d), "all candidates")
t1 = pd.DataFrame(rows)
t1.to_csv(OUT / "task1_strict_attribution.csv", index=False)

# --------------------------------------------------------------- Task 2: equal-size subsampling
rows = []
for run, d in RUNS.items():
    Kmax = int(d["scored"].sum(1).min())
    own = np.where(d["scored"], d["own"], -np.inf)
    order = np.argsort(-own, 1)
    for K in (20, 32):
        if K > Kmax:
            continue
        keep = np.zeros_like(d["scored"]); np.put_along_axis(keep, order[:, :K], True, 1)
        rows += evaluate(run, scene_arrays(d, keep), f"own top-{K}")
        if K < Kmax:                                                           # random K incl. executed, R repeats
            reps = []
            for _ in range(args.R):
                keep = np.zeros_like(d["scored"])
                for i in range(len(keep)):
                    cand = np.flatnonzero(d["scored"][i] & (np.arange(keep.shape[1]) != d["chosen"][i]))
                    keep[i, rng.choice(cand, K - 1, replace=False)] = True
                    keep[i, d["chosen"][i]] = True
                B0, args.B = args.B, 0
                reps.append(pd.DataFrame(evaluate(run, scene_arrays(d, keep), f"random {K}")))
                args.B = B0
            rows += pd.concat(reps).groupby(["run", "variant", "set"], sort=False).mean(numeric_only=True).reset_index().to_dict("records")
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "task2_equal_K.csv", index=False)

# --------------------------------------------------------------- summary
L = ["# Proposal metrics and equal-size candidate subsampling", "",
     "Strict failure = NC < 1 or DAC = 0 or TTC = 0 (proposal definition). Diff = critical - common, 95% log-bootstrap CI.", ""]
L += ["## Task 1: strict-definition attribution", "",
      "| Run | Set | n | Strict fail (rate) | Proposal | Selection (share) | Oracle-safe coverage | P(sel*) | Diff P(sel*) [CI] | Median learned rank of best safe cand. (all / sel. fail) | Best safe = top-1 |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in t1.itertuples():
    d = f"{r.p_sel_diff:+.1f} [{r.p_sel_diff_lo:+.1f}, {r.p_sel_diff_hi:+.1f}]" if r.set != "common" and not np.isnan(getattr(r, "p_sel_diff", np.nan)) else ""
    L.append(f"| {r.run} | {r.set} | {r.n} | {r.strict_fail} ({r.strict_fail_rate:.1f}%) | {r.proposal} | {r.selection} ({r.sel_share:.0f}%) | "
             f"{r.coverage:.1f}% | {r.p_sel:.1f}% | {d} | {r.rank_med_all:.0f} / {r.rank_med_sel:.0f} | {r.rank1_all:.0f}% |")
L += ["", "## Strict failure vs pilot low-PDMS failure (scene counts)", "",
      "| Run | Set | Strict | Low-PDMS | Both | Strict only | Low-PDMS only |", "|---|---|---|---|---|---|---|"]
for r in t1.itertuples():
    L.append(f"| {r.run} | {r.set} | {r.strict_fail} | {r.low_fail} | {r.both} | {r.strict_only} | {r.low_only} |")
L += ["", "## Task 2: equal-size candidate sets", "",
      "| Run | Candidates | Set | Coverage | Proposal | Selection | P(sel*) | Diff P(sel*) |", "|---|---|---|---|---|---|---|---|"]
for r in t2.itertuples():
    d = f"{r.p_sel_diff:+.1f}" if r.set != "common" and not np.isnan(getattr(r, "p_sel_diff", np.nan)) else ""
    if "p_sel_diff_lo" in t2 and not np.isnan(getattr(r, "p_sel_diff_lo", np.nan)):
        d += f" [{r.p_sel_diff_lo:+.1f}, {r.p_sel_diff_hi:+.1f}]"
    L.append(f"| {r.run} | {r.variant} | {r.set} | {r.coverage:.1f}% | {r.proposal:.1f} | {r.selection:.1f} | {r.p_sel:.1f}% | {d} |")
(OUT / "summary.md").write_text("\n".join(L))
print("\n".join(L))
