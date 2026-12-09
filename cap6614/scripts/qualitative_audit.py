"""Qualitative audit of planner failures on the frozen v2 moderate critical tier (proposal weeks 11-12).

Failure = strict definition (NC < 1, DAC = 0 or TTC = 0). Cases are chosen by rule with a fixed seed, not by hand:
  A  selection failures: per planner (Drive-JEPA, WoTE, DiffusionDrive) and per criterion family
     (longitudinal TTC/DRAC, crossing PET, proximity ped/bike/side gap), one random scene (seed 0)
  B  DiffusionDrive proposal failures (no strictly safe candidate): 3 random scenes
  C  scenes where all four planners fail: all (rendered up to --max-shared)
Also writes failures.csv: every strict failure of every planner on the moderate tier, with the failing sub-metric,
the conflict family, ego speed, intersection flag, and (for candidate planners) the attribution and safe-candidate rank.
And selection_pairs.csv: for every selection failure, the executed trajectory vs the best-ranked strictly safe
candidate (path gap, path lengths, ego progress; same path / different path), used by Fig. 9.

Each rendered case: results/qualitative_audit/<case>.png with the L0/F0/R0 cameras at the decision moment and two
bird's-eye views (map + annotated agents) at t = 0 s and t = +2 s, showing the logged human path (green), the executed
trajectory (red), the best-ranked strictly safe candidate (blue, dashed) and all other candidates (faint).

  python qualitative_audit.py [--workers N] [--max-shared 4]
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


C = CAP_ROOT
X = XP_ROOT
OUT = C / "results/qualitative_audit"
DATA = Path(os.environ["OPENSCENE_DATA_ROOT"])
CUR = 3
DUMPS = {"Drive-JEPA": "drivejepa_navtest", "WoTE": "wote_navtest", "DiffusionDrive": "diffusiondrive_navtest"}
CSV = {
    "Drive-JEPA": latest_csv(X / "results/drivejepa_navtest"),
    "WoTE": latest_csv(X / "results/wote_navtest"),
    "DiffusionDrive": latest_csv(X / "results/diffusiondrive_navtest"),
    "AutoVLA": latest_csv(X / "results/autovla_navtest_greedy"),
}
COL = {"Drive-JEPA": "tab:red", "WoTE": "tab:purple", "DiffusionDrive": "tab:orange", "AutoVLA": "tab:brown"}
M = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
     "time_to_collision_within_bound", "ego_progress", "comfort"]


def family_of(r):
    f = []
    if r.moderate_ttc or r.moderate_ttc_onc or r.moderate_drac:
        f.append("longitudinal")
    if r.moderate_pet:
        f.append("crossing")
    if r.moderate_ped or r.moderate_bike or r.moderate_lat_gap:
        f.append("proximity")
    return "+".join(f)


def why(nc, dac, ttc):
    w = []
    if nc == 0: w.append("collision (NC=0)")
    elif nc < 1: w.append("collision (NC=0.5)")
    if dac == 0: w.append("off drivable area")
    if ttc == 0: w.append("TTC violation")
    return ", ".join(w)


def load():
    D = (pd.read_csv(C / "data/criticality/navtest_tiers_v2.csv")
         .merge(pd.read_csv(C / "data/criticality/navtest_features_v2.csv")[["token", "speed0", "ttc3_relation", "pet_class"]], on="token")
         .merge(pd.read_csv(C / "data/criticality/navtest_context.csv"), on="token").set_index("token"))
    D = D[D.moderate.astype(bool)].copy()
    D["family"] = [family_of(r) for r in D.itertuples()]
    cand = {}
    for p, n in DUMPS.items():
        z = dict(np.load(X / "dumps" / f"{n}.npz"))  # load once; NpzFile re-reads an array on every access
        idx = {t: i for i, t in enumerate(z["token"])}
        cand[p] = (z, idx)
    av = np.load(X / "results/autovla/replay_autovla_navtest_greedy.npz", allow_pickle=True)
    av_idx = {t: i for i, t in enumerate(av["tokens"])}
    off = {p: pd.read_csv(f).query("token != 'average'").set_index("token") for p, f in CSV.items()}
    return D, cand, (av, av_idx), off


def failures(D, cand, off):
    rows = []
    for p in CSV:
        o = off[p].reindex(D.index)
        for t, r in o.iterrows():
            nc, dac, ttc = float(r.no_at_fault_collisions), float(r.drivable_area_compliance), float(r.time_to_collision_within_bound)
            if not (nc < 1 or dac == 0 or ttc == 0):
                continue
            row = dict(planner=p, token=t, log=D.loc[t, "log_name"], family=D.loc[t, "family"], why=why(nc, dac, ttc),
                       PDMS=float(r.score), EP=float(r.ego_progress), speed0=D.loc[t, "speed0"],
                       intersection=D.loc[t, "in_intersection"], city=D.loc[t, "city"],
                       ttc_relation=D.loc[t, "ttc3_relation"], pet_class=D.loc[t, "pet_class"])
            if p in cand:
                z, idx = cand[p]; i = idx[t]
                sub = z["sim_sub"][i]; sc = z["scored"][i]
                safe = (sub[:, 0] == 1) & (sub[:, 1] == 1) & (sub[:, 3] == 1) & sc
                own = np.where(sc, z["own_score"][i], -np.inf)
                row["attribution"] = "selection" if safe.any() else "proposal"
                if safe.any():
                    b = int(np.argmax(np.where(safe, own, -np.inf)))
                    row["safe_rank"] = int(1 + (own > own[b]).sum())
                    row["safe_PDMS"] = float(z["sim_final"][i, b])
                row["n_safe"] = int(safe.sum()); row["K"] = int(sc.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def selection_pairs(F, cand):
    """Executed vs best-ranked strictly safe candidate for every selection failure (Fig. 9).

    path_gap: mean distance from the safe candidate's path to the executed path, both densified (20 points per
    segment) and cut to their common arc length; < 0.5 m counts as the same path. dlen = executed minus safe path
    length over the 4 s horizon; |dlen| <= 0.5 m counts as the same distance.
    """
    S = F[F.attribution == "selection"]
    rows = []
    for p in DUMPS:
        z, idx = cand[p]
        for t in S[S.planner == p].token:
            i = idx[t]; sub = z["sim_sub"][i]; sc = z["scored"][i]
            safe = (sub[:, 0] == 1) & (sub[:, 1] == 1) & (sub[:, 3] == 1) & sc
            own = np.where(sc, z["own_score"][i], -np.inf)
            b = int(np.argmax(np.where(safe, own, -np.inf))); e = int(z["chosen"][i])
            pe = np.vstack([[0, 0], z["proposals"][i, e, :, :2]]); ps = np.vstack([[0, 0], z["proposals"][i, b, :, :2]])
            L = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
            dense = np.concatenate([np.linspace(pe[k], pe[k + 1], 20) for k in range(len(pe) - 1)])
            dense_s = np.concatenate([np.linspace(ps[k], ps[k + 1], 20) for k in range(len(ps) - 1)])
            n_ = min(L(pe), L(ps))

            def upto(d, l):
                c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]
                return d[c <= l + 1e-6]
            a, bb = upto(dense, n_), upto(dense_s, n_)
            gap = np.mean([np.min(np.linalg.norm(a - q, axis=1)) for q in bb]) if len(a) and len(bb) else np.nan
            ep = sub[:, 4]
            rows.append(dict(planner=p, token=t, path_gap=gap, len_exec=L(pe), len_safe=L(ps), ep_exec=ep[e],
                             ep_safe=ep[b], why=S[(S.planner == p) & (S.token == t)].why.iloc[0]))
    R = pd.DataFrame(rows); R["dlen"] = R.len_exec - R.len_safe
    R["type"] = np.where(R.path_gap < 0.5, np.where(R.dlen > 0.5, "same path, executed goes further",
                                                    np.where(R.dlen < -0.5, "same path, executed goes less far",
                                                             "same path, ~same distance")), "different path")
    return R


def to_local_xy(p):
    return np.vstack([[0, 0], p[:, :2]])


def se2_to_global(o, local):
    c, s = np.cos(o[2]), np.sin(o[2])
    return local[:, :2] @ np.array([[c, s], [-s, c]]) + o[:2]


def global_to_local(o, xy):
    c, s = np.cos(o[2]), np.sin(o[2])
    return (xy - o[:2]) @ np.array([[c, -s], [s, c]])


def render(job):
    from PIL import Image
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.visualization.bev import add_configured_bev_on_ax
    from navsim.visualization.plots import configure_ax, configure_bev_ax
    name, token, log, trajs, title = job
    try:
        sf = SceneFilter(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True,
                         log_names=[log], tokens=[token])
        sc = SensorConfig(cam_f0=True, cam_l0=True, cam_l1=False, cam_l2=False, cam_r0=True, cam_r1=False,
                          cam_r2=False, cam_b0=False, lidar_pc=False)
        scene = SceneLoader(DATA / "navsim_logs/test", DATA / "sensor_blobs/test", sf, sensor_config=sc).get_scene_from_token(token)
        poses = np.array([f.ego_status.ego_pose for f in scene.frames], dtype=np.float64)
        o = poses[CUR]
        fig = plt.figure(figsize=(16, 10))
        cams = [Image.fromarray(getattr(scene.frames[CUR].cameras, c).image) for c in ("cam_l0", "cam_f0", "cam_r0")]
        w = 640; cams = [im.resize((w, int(im.height * w / im.width))) for im in cams]
        strip = Image.new("RGB", (3 * w, cams[0].height)); [strip.paste(im, (k * w, 0)) for k, im in enumerate(cams)]
        axc = fig.add_axes([0.0, 0.64, 1.0, 0.30]); axc.imshow(strip); axc.axis("off")
        for k, fi in enumerate((CUR, CUR + 4)):
            ax = fig.add_axes([0.03 + 0.5 * k, 0.02, 0.45, 0.60])
            add_configured_bev_on_ax(ax, scene.map_api, scene.frames[fi])
            pl = lambda xy, **kw: ax.plot(xy[:, 1], xy[:, 0], **kw)
            loc = lambda local: global_to_local(poses[fi], se2_to_global(o, local))
            for t in trajs.get("others", []):
                pl(loc(to_local_xy(t)), color="0.4", lw=0.6, alpha=0.25, zorder=5)
            pl(global_to_local(poses[fi], poses[CUR:, :2]), color="tab:green", lw=2.2, marker="o", ms=3, zorder=11,
               label="logged human")
            for lab, (t, col, ls) in trajs["main"].items():
                pl(loc(to_local_xy(t)), color=col, lw=2.6, ls=ls, marker="o", ms=3, zorder=12, label=lab)
            configure_bev_ax(ax); configure_ax(ax)
            ax.set_title(f"t = {0.5 * (fi - CUR):+.1f} s", fontsize=11)
            if k == 0:
                ax.legend(loc="lower left", fontsize=8)
        fig.suptitle(title, fontsize=10, y=0.995, va="top")
        fig.savefig(OUT / f"{name}.png", dpi=80); plt.close(fig)
        return name, None
    except Exception as e:
        return name, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-shared", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    D, cand, (av, av_idx), off = load()
    F = failures(D, cand, off)
    F.to_csv(OUT / "failures.csv", index=False)
    selection_pairs(F, cand).to_csv(OUT / "selection_pairs.csv", index=False)

    def cand_traj(p, t, mode):
        z, idx = cand[p]; i = idx[t]
        sub, sc = z["sim_sub"][i], z["scored"][i]
        safe = (sub[:, 0] == 1) & (sub[:, 1] == 1) & (sub[:, 3] == 1) & sc
        own = np.where(sc, z["own_score"][i], -np.inf)
        ex = int(z["chosen"][i])
        main = {f"{p} executed (PDMS {z['sim_final'][i, ex]:.2f}; {why(*sub[ex, [0, 1, 3]])})": (z["proposals"][i, ex], "tab:red", "-")}
        if mode == "selection" and safe.any():
            b = int(np.argmax(np.where(safe, own, -np.inf)))
            main[f"best-ranked safe candidate (own rank {int(1 + (own > own[b]).sum())}, PDMS {z['sim_final'][i, b]:.2f})"] = \
                (z["proposals"][i, b], "tab:blue", "--")
        others = [z["proposals"][i, j] for j in np.flatnonzero(sc) if j != ex]
        return dict(main=main, others=others)

    jobs, cases = [], []
    # A: selection failures per planner x family
    for p in DUMPS:
        for fam in ("longitudinal", "crossing", "proximity"):
            pool = F[(F.planner == p) & (F.attribution == "selection") & F.family.str.contains(fam)]
            if len(pool):
                r = pool.iloc[rng.integers(len(pool))]
                name = f"A_{p.replace('-', '')}_{fam}_{r.token}"
                cases.append(dict(case=name, type="A selection failure", planner=p, family=r.family, token=r.token,
                                  why=r.why, safe_rank=r.get("safe_rank"), PDMS=r.PDMS, safe_PDMS=r.get("safe_PDMS"),
                                  speed0=r.speed0, n_pool=len(pool)))
                jobs.append((name, r.token, r.log, cand_traj(p, r.token, "selection"),
                             f"[A] {p} selection failure, {r.family} scene {r.token}  |  executed: {r.why}  |  ego speed {r.speed0:.1f} m/s"))
    # B: DiffusionDrive proposal failures
    pool = F[(F.planner == "DiffusionDrive") & (F.attribution == "proposal")]
    for r in pool.iloc[rng.permutation(len(pool))[:3]].itertuples():
        name = f"B_DiffusionDrive_proposal_{r.token}"
        cases.append(dict(case=name, type="B proposal failure", planner="DiffusionDrive", family=r.family, token=r.token,
                          why=r.why, PDMS=r.PDMS, speed0=r.speed0, n_pool=len(pool)))
        jobs.append((name, r.token, r.log, cand_traj("DiffusionDrive", r.token, "proposal"),
                     f"[B] DiffusionDrive proposal failure (no strictly safe mode among 20), {r.family} scene {r.token}  |  {r.why}"))
    # C: shared failures (all four planners)
    cnt = F.groupby("token").planner.nunique()
    shared = cnt[cnt == 4].index.tolist()
    for t in list(rng.permutation(shared))[: a.max_shared]:
        main = {}
        for p in CSV:
            if p in cand:
                z, idx = cand[p]; i = idx[t]; tr = z["proposals"][i, int(z["chosen"][i])]
            else:
                tr = av["proposals"][av_idx[t], int(av["chosen"][av_idx[t]])]
            w = F[(F.token == t) & (F.planner == p)].why.iloc[0]
            main[f"{p} ({w})"] = (tr, COL[p], "-")
        r = F[F.token == t].iloc[0]
        name = f"C_shared_{t}"
        cases.append(dict(case=name, type="C all four fail", planner="all", family=r.family, token=t,
                          why="; ".join(f"{p}: {F[(F.token == t) & (F.planner == p)].why.iloc[0]}" for p in CSV),
                          speed0=r.speed0, n_pool=len(shared)))
        jobs.append((name, t, r.log, dict(main=main), f"[C] all four planners fail, {r.family} scene {t}  |  ego speed {r.speed0:.1f} m/s"))
    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    print(f"{len(F)} strict failures on v2 moderate; {len(shared)} scenes failed by all four planners; rendering {len(jobs)} cases", flush=True)
    with Pool(a.workers) as pool_:
        for name, err in pool_.imap_unordered(render, jobs):
            print(("FAILED " + name + " " + err) if err else ("ok " + name), flush=True)


if __name__ == "__main__":
    main()
