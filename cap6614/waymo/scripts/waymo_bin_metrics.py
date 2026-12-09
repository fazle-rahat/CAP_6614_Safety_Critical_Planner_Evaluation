"""Six-bin results on Waymo val, the same code as presentation/build/bin_metrics.py (navtest), run on Waymo.

Bins (frozen v2 tiers are nested: strict ⊂ moderate ⊂ lenient):
  cumulative  Strict (S), Moderate (M), Lenient (L)
  exclusive   M∖S (moderate but not strict), L∖M (lenient but not moderate), Not critical (outside lenient)
For every bin and planner: PDMS, strict safe rate, strict failures split into proposal / selection, oracle-safe
coverage, selector error, and the difference to the Not-critical bin with 95% segment-bootstrap CIs (2,000 resamples).

Scene universe: scored scenes where the logged human passes NC, DAC and TTC (human-feasible, as in waymo_eval.py);
--all-scenes uses every scored scene.

  python waymo_bin_metrics.py [--all-scenes]
Output: waymo/results/bins[_all_scenes]/{bin_metrics,bin_composition}.csv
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
ap = argparse.ArgumentParser()
ap.add_argument("--all-scenes", action="store_true")
args = ap.parse_args()
OUT = W / ("results/bins_all_scenes" if args.all_scenes else "results/bins")
OUT.mkdir(parents=True, exist_ok=True)
last = lambda e: sorted(glob.glob(str(W / "results" / e / "2*.csv")))[-1]
CSV = {"Drive-JEPA": last("drivejepa_waymo_val"), "WoTE": last("wote_waymo_val"),
       "DiffusionDrive": last("diffusiondrive_waymo_val"), "AutoVLA": last("autovla_waymo_val_greedy"),
       "Human": last("human_waymo_val_map2")}
DUMPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val"}
X = W  # dumps live in W / "dumps"
B = 2000
rng = np.random.default_rng(0)

T = pd.read_csv(W / "data/criticality/waymo_val_tiers_v2.csv")
scored = set(pd.read_csv(CSV["Human"]).token)
T = T[T.token.isin(scored)]
if not args.all_scenes:
    T = T[T.token.isin(set(pd.read_csv(W / "data/criticality/waymo_val_human_feasible.csv").token))]
T = T.reset_index(drop=True)
S, M, L = (T[k].astype(bool).values for k in ("strict", "moderate", "lenient"))
assert not (S & ~M).any() and not (M & ~L).any(), "tiers are not nested"
BINS = {"Strict": S, "Moderate": M, "Lenient": L, "Moderate − Strict": M & ~S, "Lenient − Moderate": L & ~M,
        "Not critical": ~L}
REF = ~L
logs, log_idx = np.unique(T.log_name, return_inverse=True)
NL = len(logs)
W = np.stack([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(B)]).astype(float)

# ---------------------------------------------------------------- composition
comp = []
for name, m in BINS.items():
    tier = {"Strict": "strict", "Moderate": "moderate", "Lenient": "lenient", "Moderate − Strict": "moderate",
            "Lenient − Moderate": "lenient", "Not critical": None}[name]
    row = dict(bin=name, n=int(m.sum()), logs=int(len(np.unique(log_idx[m]))))
    if tier:
        f = lambda k: T[f"{tier}_{k}"].astype(bool).values & m
        lon = f("ttc") | f("ttc_onc") | f("drac")
        cro = f("pet")
        pro = f("ped") | f("bike") | f("lat_gap")
        row.update(ttc=int((f("ttc") | f("ttc_onc")).sum()), drac=int(f("drac").sum()), pet=int(cro.sum()),
                   ped=int(f("ped").sum()), bike=int(f("bike").sum()), lat_gap=int(f("lat_gap").sum()),
                   longitudinal=int(lon.sum()), crossing=int(cro.sum()), proximity=int(pro.sum()),
                   multi_family=int(((lon.astype(int) + cro + pro) > 1).sum()))
    comp.append(row)
comp = pd.DataFrame(comp)
comp.to_csv(OUT / "bin_composition.csv", index=False)
print(comp.to_string())


# ---------------------------------------------------------------- helpers
def ratio_bs(num, den, m):
    """Point estimate sum(num)/sum(den) over mask m, and bootstrap draws over logs."""
    n = np.bincount(log_idx[m], weights=num[m], minlength=NL)
    d = np.bincount(log_idx[m], weights=den[m], minlength=NL)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n.sum() / d.sum(), (W @ n) / (W @ d)


def diff(num, den, m):
    a, ba = ratio_bs(num, den, m)
    b, bb = ratio_bs(num, den, REF)
    dd = ba - bb
    return 100 * (a - b), 100 * np.nanpercentile(dd, 2.5), 100 * np.nanpercentile(dd, 97.5)


rows = []
for p, path in CSV.items():
    r = pd.read_csv(path)
    r = r[r.token != "average"].set_index("token").reindex(T.token)
    ok = (r["valid"].astype(str) == "True").values
    score = r["score"].astype(float).values
    nc, dac, ttc = (r[k].astype(float).values for k in
                    ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"))
    safe = ((nc == 1) & (dac == 1) & (ttc == 1)).astype(float)
    one = ok.astype(float)
    att = None
    if p in DUMPS:
        z = np.load(X / "dumps" / f"{DUMPS[p]}.npz")
        mt = list(z["metrics"])
        snc, sdac, sttc = (z["sim_sub"][..., mt.index(k)] for k in
                           ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"))
        s = (snc == 1) & (sdac == 1) & (sttc == 1) & z["scored"]
        i = np.arange(len(z["token"]))
        a = pd.DataFrame(dict(token=z["token"], has=s.any(1), ex=s[i, z["chosen"]])).set_index("token").reindex(T.token)
        att = (a.has.values.astype(bool), a.ex.values.astype(bool))
    for name, m0 in BINS.items():
        m = m0 & ok
        row = dict(bin=name, planner=p, n=int(m.sum()))
        row["PDMS"] = 100 * np.nanmean(score[m])
        row["dPDMS"], row["dPDMS_lo"], row["dPDMS_hi"] = diff(np.nan_to_num(score), one, m) if name != "Not critical" else (np.nan,) * 3
        row["safe_n"] = int(safe[m].sum())
        row["safe_rate"] = 100 * safe[m].mean()
        row["fail_n"] = int(m.sum() - safe[m].sum())
        row["dSafe"], row["dSafe_lo"], row["dSafe_hi"] = diff(safe, one, m) if name != "Not critical" else (np.nan,) * 3
        if att:
            has, ex = att
            row["has_safe_n"] = int((has & m).sum())
            row["coverage"] = 100 * (has & m).sum() / m.sum()
            row["selection_n"] = int((has & ~ex & m).sum())
            row["proposal_n"] = int((~has & m).sum())
            row["sel_share"] = 100 * row["selection_n"] / max(row["selection_n"] + row["proposal_n"], 1)
            row["sel_err"] = 100 * row["selection_n"] / max(row["has_safe_n"], 1)
            num = (has & ~ex).astype(float)
            row["dSel"], row["dSel_lo"], row["dSel_hi"] = diff(num, has.astype(float), m) if name != "Not critical" else (np.nan,) * 3
            row["exec_unsafe_dump_n"] = int((~ex & m).sum())
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(OUT / "bin_metrics.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(1).to_string())
