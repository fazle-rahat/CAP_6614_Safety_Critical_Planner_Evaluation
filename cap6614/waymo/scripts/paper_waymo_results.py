"""Numbers and per-scene tables for the Waymo results section of the paper (mirrors the navtest Section 5 analyses).

Universe: human-feasible Waymo scenes (5,255; the declared primary universe). Miner: the frozen v2 tiers
(thresholds frozen on navtest, 25 Nov 2026). Definitions are the navtest ones:
  strictly safe = NC = 1 and DAC = 1 and TTC = 1; proposal / selection failure; P(sel*) = P(executed unsafe | >= 1 safe
  candidate); ordinary ("common") scenes = not lenient under the same miner. CIs: 95% bootstrap over segments, B = 2000.

Outputs (waymo/results/paper_v2/):
  tiers.csv          tier vs rest of the universe: PDMS delta, strict-safe rate, P(sel*) vs common      (Fig. 2 / 5.1)
  sweep.csv          each criterion alone at each published threshold vs rest                         (Fig. 3)
  maxyield.csv       the navtest-selected maximum-yield thresholds applied unchanged to Waymo (v2 features) (5.4)
  attribution.csv    moderate tier: failures, proposal / selection split, coverage; P(sel*) common vs moderate,
                     all candidates and own top-20                                                     (Table 3, Fig. 4)
  failures.csv       every strict failure of every planner on the moderate tier                     (Fig. 5, 8)
  selection_pairs.csv executed vs best-ranked safe candidate in each selection failure (moderate)   (Fig. 9)

  python paper_waymo_results.py [--B 2000] [--out DIR]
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
OUT = W / "results/paper_v2"
EXPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val",
        "AutoVLA": "autovla_waymo_val_greedy", "Human": "human_waymo_val_map2"}
DUMPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val"}
CAND = list(DUMPS)
SAFE = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")
FAM = {"longitudinal": ("ttc", "ttc_onc", "drac"), "crossing": ("pet",), "proximity": ("ped", "bike", "lat_gap")}
# criterion -> (feature column, direction, sweep values = the published grid of criticality_v2_tiers.CRIT)
CRIT = {"ttc": ("ttc3_min", "<", [1.0, 1.22, 1.5, 2.0, 3.0]),
        "drac": ("drac_max", ">", [3.35, 3.4, 3.5, 5.0, 6.0]),
        "pet": ("pet_min", "<", [1.0, 1.5, 2.0]),
        "ped": ("ped_min", "<", [1.0, 1.5]),
        "bike": ("bike_min", "<", [0.91, 1.0, 1.5, 2.0]),
        "lat_gap": ("lat_gap_min", "<", [0.5])}
MAXYIELD = {"ttc": 3.0, "pet": 1.5, "drac": 3.35, "lat_gap": 0.5, "ped": 1.5, "bike": 1.0}  # navtest-selected maximum-yield set

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--out", default=str(OUT))
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ universe, tiers, features
feas = pd.read_csv(W / "data/criticality/waymo_val_human_feasible.csv").token
F = pd.read_csv(W / "data/criticality/waymo_val_features_v2.csv").set_index("token")
F = F.loc[F.index.intersection(feas)]
U = F.index
seg = F.log_name.values
TIERS = {"v2": pd.read_csv(W / "data/criticality/waymo_val_tiers_v2.csv").set_index("token").reindex(U)}
CX = pd.read_csv(W / "data/criticality/waymo_val_context.csv").set_index("token").reindex(U)

# ------------------------------------------------------------------ per-scene outcomes
Y = {}
for p, e in EXPS.items():
    r = pd.read_csv(sorted(glob.glob(str(W / f"results/{e}/*.csv")))[-1])
    r = r[r.token != "average"].set_index("token").reindex(U)
    nc, dac, ttc = (r[k].astype(float).values for k in SAFE)
    Y[p] = pd.DataFrame(dict(PDMS=100 * r.score.astype(float).values,
                             safe=((nc == 1) & (dac == 1) & (ttc == 1)).astype(float),
                             nc=nc, dac=dac, ttc=ttc, ep=r.ego_progress.astype(float).values), index=U)
Z = {}
for p, d in DUMPS.items():
    z = np.load(W / "dumps" / f"{d}.npz")
    m = list(z["metrics"])
    k = pd.Index(z["token"]).get_indexer(U)
    sub = z["sim_sub"][k]
    sc = z["scored"][k]
    safe = (sub[..., m.index(SAFE[0])] == 1) & (sub[..., m.index(SAFE[1])] == 1) & (sub[..., m.index(SAFE[2])] == 1) & sc
    own = np.where(sc, z["own_score"][k], -np.inf)
    own[~np.isfinite(own)] = -np.inf
    ch = z["chosen"][k]
    i = np.arange(len(U))
    rank = np.empty(own.shape, int)
    order = np.argsort(-own, axis=1, kind="stable")
    rank[i[:, None], order] = np.arange(own.shape[1])[None] + 1
    top20 = (rank <= 20) & sc
    Z[p] = dict(safe=safe, own=own, rank=rank, chosen=ch, sim_final=z["sim_final"][k], proposals=z["proposals"][k],
                sub=sub, m=m, has=safe.any(1), has20=(safe & top20).any(1), ex=safe[i, ch])

# ------------------------------------------------------------------ bootstrap over segments
ul = np.unique(seg)
groups = {g: np.flatnonzero(seg == g) for g in ul}
PICKS = [np.concatenate([groups[g] for g in rng.choice(ul, len(ul))]) for _ in range(args.B)]


def diff_ci(a, b, va, vb=None, ratio=False):
    """95% CI of mean(va over mask a) - mean(vb over mask b) under the segment bootstrap (a, b boolean masks).
    ratio: va / vb are (num, den) pairs and the statistic is sum(num) / sum(den)."""
    vb = va if vb is None else vb
    out = []
    for ix in PICKS:
        ma, mb = a[ix], b[ix]
        if ratio:
            na, da = va[0][ix][ma].sum(), va[1][ix][ma].sum()
            nb, db = vb[0][ix][mb].sum(), vb[1][ix][mb].sum()
            if da == 0 or db == 0:
                continue
            out.append(100 * (na / da - nb / db))
        else:
            if ma.sum() == 0 or mb.sum() == 0:
                continue
            out.append(np.nanmean(va[ix][ma]) - np.nanmean(vb[ix][mb]))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def set_row(name, mask, rest, extra=None):
    rows = []
    for p in EXPS:
        y = Y[p]
        r = dict(set=name, planner=p, n=int(mask.sum()), segments=len(np.unique(seg[mask])),
                 PDMS=y.PDMS.values[mask].mean(), PDMS_rest=y.PDMS.values[rest].mean(),
                 safe_rate=100 * y.safe.values[mask].mean(), safe_rest=100 * y.safe.values[rest].mean())
        r["delta"] = r["PDMS"] - r["PDMS_rest"]
        r["delta_lo"], r["delta_hi"] = diff_ci(mask, rest, y.PDMS.values)
        r["dsafe"] = r["safe_rate"] - r["safe_rest"]
        r["dsafe_lo"], r["dsafe_hi"] = diff_ci(mask, rest, 100 * y.safe.values)
        rows.append(r | (extra or {}))
    return rows


# ------------------------------------------------------------------ 5.1 tiers vs rest; sweep; max-yield
rows = []
for mnr, T in TIERS.items():
    for t in ("strict", "moderate", "lenient"):
        m = T[t].astype(bool).values
        rows += set_row(t, m, ~m, dict(miner=mnr))
pd.DataFrame(rows).to_csv(OUT / "tiers.csv", index=False)

rows = []
for mnr in TIERS:
    for c, (c2, d, grid) in CRIT.items():
        x = F[c2].astype(float).values
        for v in grid:
            m = np.nan_to_num(x < v if d == "<" else x > v, nan=0).astype(bool) & ~np.isnan(x)
            if m.sum() == 0:
                rows += [dict(miner=mnr, criterion=c, value=v, planner=p, n=0) for p in EXPS]
                continue
            rows += set_row(f"{c}={v} alone", m, ~m, dict(miner=mnr, criterion=c, value=v))
pd.DataFrame(rows).to_csv(OUT / "sweep.csv", index=False)

m = np.zeros(len(U), bool)
for c, v in MAXYIELD.items():
    c2, d, _ = CRIT[c]
    x = F[c2].astype(float).values
    m |= np.nan_to_num(x < v if d == "<" else x > v, nan=0).astype(bool) & ~np.isnan(x)
pd.DataFrame(set_row("navtest max-yield thresholds", m, ~m)).to_csv(OUT / "maxyield.csv", index=False)

# ------------------------------------------------------------------ 5.2 attribution and selector error
rows = []
for mnr, T in TIERS.items():
    mod, com = T.moderate.astype(bool).values, ~T.lenient.astype(bool).values
    fam = {f: np.any([T.get(f"moderate_{c}", pd.Series(False, index=U)).astype(bool).values for c in cs], axis=0)
           for f, cs in FAM.items()}
    for p in CAND:
        z, y = Z[p], Y[p]
        fail = y.safe.values == 0
        r = dict(miner=mnr, planner=p, n_moderate=int(mod.sum()), K=int(z["safe"].shape[1] if p != "WoTE" else 32),
                 fail=int((fail & mod).sum()), proposal=int((fail & mod & ~z["has"]).sum()),
                 selection=int((fail & mod & z["has"]).sum()), coverage=100 * z["has"][mod].mean())
        for var, has in (("all", z["has"]), ("top20", z["has20"])):
            # top-20 variant: a safe candidate must exist among the planner's own top 20 (executed = rank 1)
            num, den = (has & fail).astype(float), has.astype(float)
            for nm, mk in (("common", com), ("moderate", mod), *[(f"fam_{f}", fam[f] & mod) for f in FAM]):
                r[f"psel_{var}_{nm}"] = 100 * num[mk].sum() / max(den[mk].sum(), 1)
            r[f"psel_{var}_diff"] = r[f"psel_{var}_moderate"] - r[f"psel_{var}_common"]
            r[f"psel_{var}_lo"], r[f"psel_{var}_hi"] = diff_ci(mod, com, (num, den), ratio=True)
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "attribution.csv", index=False)


# ------------------------------------------------------------------ 5.5 failures and selection pairs (moderate tier)
def why(nc, dac, ttc):
    w = []
    if nc == 0: w.append("collision (NC=0)")
    elif nc < 1: w.append("collision (NC=0.5)")
    if dac == 0: w.append("off drivable area")
    if ttc == 0: w.append("TTC violation")
    return ", ".join(w)


def path_gap(a, b):
    """Mean distance from the shorter path's poses to the longer path's polyline (both start at the ego)."""
    la = np.linalg.norm(np.diff(a, axis=0, prepend=0), axis=1).sum()
    lb = np.linalg.norm(np.diff(b, axis=0, prepend=0), axis=1).sum()
    s, l = (a, b) if la <= lb else (b, a)
    poly = np.vstack([[0, 0], l])
    seg0, seg1 = poly[:-1], poly[1:]
    v = seg1 - seg0
    w = s[:, None, :] - seg0[None]
    t = np.clip((w * v[None]).sum(-1) / np.maximum((v ** 2).sum(-1), 1e-9)[None], 0, 1)
    return np.linalg.norm(w - t[..., None] * v[None], axis=-1).min(1).mean(), la, lb


T = TIERS["v2"]
mod = T.moderate.astype(bool).values
famname = ["+".join(f for f, cs in FAM.items() if any(bool(T.get(f"moderate_{c}", pd.Series(False, index=U)).iloc[j])
                                                    for c in cs)) for j in range(len(U))]
fr, pr = [], []
for p in EXPS:
    if p == "Human":
        continue
    y = Y[p]
    for j in np.flatnonzero(mod & (y.safe.values == 0)):
        t = U[j]
        r = dict(planner=p, token=t, log=seg[j], family=famname[j], why=why(y.nc.iloc[j], y.dac.iloc[j], y.ttc.iloc[j]),
                 PDMS=y.PDMS.iloc[j] / 100, EP=y.ep.iloc[j], speed0=F.speed0.iloc[j],
                 intersection=CX.in_intersection.iloc[j], city=CX.city.iloc[j])
        if p in Z:
            z = Z[p]
            s = z["safe"][j]
            r["attribution"] = "selection" if s.any() else "proposal"
            r["n_safe"], r["K"] = int(s.sum()), int(np.isfinite(z["own"][j]).sum())
            if s.any():
                b = int(np.argmax(np.where(s, z["own"][j], -np.inf)))
                r["safe_rank"] = int(z["rank"][j, b])
                r["safe_PDMS"] = float(z["sim_final"][j, b])
                a_, b_ = z["proposals"][j, z["chosen"][j], :, :2].astype(float), z["proposals"][j, b, :, :2].astype(float)
                g, la, lb = path_gap(a_, b_)
                dl = la - lb
                typ = "different path" if g >= 0.5 else ("same path, executed goes further" if dl > 0.5 else
                                                         "same path, executed goes less far" if dl < -0.5 else
                                                         "same path, ~same distance")
                pr.append(dict(planner=p, token=t, path_gap=g, len_exec=la, len_safe=lb, dlen=dl, type=typ,
                               why=r["why"], family=r["family"]))
        fr.append(r)
pd.DataFrame(fr).to_csv(OUT / "failures.csv", index=False)
pd.DataFrame(pr).to_csv(OUT / "selection_pairs.csv", index=False)

# ------------------------------------------------------------------ console summary
pd.set_option("display.width", 250)
A = pd.read_csv(OUT / "attribution.csv")
print(A[["miner", "planner", "n_moderate", "fail", "proposal", "selection", "coverage", "psel_all_common",
         "psel_all_moderate", "psel_all_diff", "psel_all_lo", "psel_all_hi", "psel_top20_diff", "psel_top20_lo",
         "psel_top20_hi", "psel_all_fam_longitudinal"]].round(1).to_string(index=False))
Tt = pd.read_csv(OUT / "tiers.csv")
print(Tt[["miner", "set", "planner", "n", "segments", "PDMS", "delta", "delta_lo", "delta_hi", "safe_rate", "dsafe"]].round(1).to_string(index=False))
print(pd.read_csv(OUT / "maxyield.csv")[["planner", "n", "segments", "PDMS", "delta", "delta_lo", "delta_hi", "dsafe"]].round(1).to_string(index=False))
P = pd.DataFrame(pr)
print(len(fr), "failures;", len(P), "selection pairs;", P.type.value_counts().to_dict(), "median dlen", P.dlen.median())
print("safe rank median", pd.DataFrame(fr).safe_rank.median(), "gain median",
      (pd.DataFrame(fr).safe_PDMS - pd.DataFrame(fr).PDMS).median())
