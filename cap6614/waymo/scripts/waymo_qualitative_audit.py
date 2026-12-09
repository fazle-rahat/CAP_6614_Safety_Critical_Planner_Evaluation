"""Qualitative audit of planner failures on Waymo (moderate tier + unflagged scene types), mirroring
scripts/qualitative_audit.py on navtest. Cases are chosen by rule with a fixed seed (0), not by hand:
  A  selection failures: per planner (Drive-JEPA, WoTE, DiffusionDrive) x conflict family, one random scene
  B  DiffusionDrive proposal failures (no strictly safe mode among 20): up to 3 random scenes
  C  moderate scenes failed by all four planners: all (up to --max-shared)
  D  unflagged (not lenient) failures of the two scene types NAVSIM's curation removes (waymo report §2):
     D-queue    human stays stopped behind a stationary road user < 8 m ahead, >= 3 of 4 planners fail
     D-follower ego moving with a follower at time headway < 1 s, >= 3 of 4 planners fail
     one random scene each.

Each case: waymo/results/paper_v2/qualitative/<case>.png with the WAYMO_FRONT_LEFT / FRONT / FRONT_RIGHT images at the
decision moment above two bird's-eye views at t = 0 s and t = +2 s (forward is up; road surface grey, crosswalks
hatched, vehicles blue, pedestrians orange, cyclists magenta, ego black): logged human path (green), executed
trajectory (red), best-ranked strictly safe candidate (blue, dashed), other scored candidates (faint grey).
Inputs: waymo/results/paper_v2/failures.csv (paper_waymo_results.py), waymo/results/diag/missed_failures_context_wide.csv.

  python waymo_qualitative_audit.py [--workers N] [--max-shared 4] [--paper-dir DIR]
"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon as MPoly  # noqa: E402
from PIL import Image  # noqa: E402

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
sys.path.insert(0, str(Path(__file__).resolve().parent))  
from waymo_map import WaymoMap  # noqa: E402

LOGS = W / "data/perception_val/navsim_logs/waymo_val"
BLOBS = W / "data/perception_val/sensor_blobs/waymo_val"
MAPS = W / "data/perception_val/maps"
OUT = W / "results/paper_v2/qualitative"
DUMPS = {"Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val", "DiffusionDrive": "diffusiondrive_waymo_val"}
PLANNERS = ["Drive-JEPA", "WoTE", "DiffusionDrive", "AutoVLA"]
COL = {"Drive-JEPA": "#0F4D92", "WoTE": "#B64342", "DiffusionDrive": "#42949E", "AutoVLA": "#9A4D8E"}
AGENT = {"vehicle": "#1f5fbf", "pedestrian": "#e07b00", "bicycle": "#c0007a"}
SAFE = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")
FWD, BACK, SIDE = 45.0, 12.0, 22.0


def why(nc, dac, ttc):
    w = []
    if nc == 0: w.append("collision (NC=0)")
    elif nc < 1: w.append("collision (NC=0.5)")
    if dac == 0: w.append("off drivable area")
    if ttc == 0: w.append("TTC violation")
    return ", ".join(w)


def se2(T):
    """4x4 ego2global -> (x, y, yaw) in the map plane. Planner trajectories, boxes and the map are 2D, so all BEV
    transforms use SE2; mixing a 3D pose with z = 0 points shifts everything by metres on hills (pitch x height)."""
    T = np.asarray(T, float)
    return np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])])


def local_to_global(o, xy):
    c, s = np.cos(o[2]), np.sin(o[2])
    return xy @ np.array([[c, s], [-s, c]]) + o[:2]


def global_to_local(o, xy):
    c, s = np.cos(o[2]), np.sin(o[2])
    return (xy - o[:2]) @ np.array([[c, -s], [s, c]])


def box_corners(b):
    x, y, _, l, w, _, h = b[:7]
    c, s = np.cos(h), np.sin(h)
    d = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
    return d @ np.array([[c, s], [-s, c]]) + [x, y]


def bev(ax, frames, k0, kf, wmap, trajs, title):
    """BEV of frame kf in its own ego frame; trajectories are given in the k0 (decision moment) ego frame."""
    o0, of = se2(frames[k0]["ego2global"]), se2(frames[kf]["ego2global"])
    P = lambda xy: (-xy[:, 1], xy[:, 0])  # noqa: E731  (forward up, left on the left)
    # map: global -> frame kf
    G2F = lambda xy: global_to_local(of, np.asarray(xy)[:, :2])  # noqa: E731
    from shapely.geometry import box as sbox
    from shapely.affinity import affine_transform
    win_local = sbox(-BACK - 10, -SIDE - 10, FWD + 10, SIDE + 10)
    c_, s_ = np.cos(of[2]), np.sin(of[2])
    win_g = affine_transform(win_local, [c_, -s_, s_, c_, of[0], of[1]])
    for geom in wmap.road_surface():
        g = geom.intersection(win_g)
        for poly in getattr(g, "geoms", [g]):
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            xy = G2F(np.asarray(poly.exterior.coords))
            ax.add_patch(MPoly(np.c_[P(xy)], closed=True, facecolor="#d9d9d9", edgecolor="#9a9a9a", lw=0.6, zorder=1))
    for cw in wmap.crosswalks:
        g = cw.intersection(win_g)
        if g.is_empty or g.geom_type != "Polygon":
            continue
        xy = G2F(np.asarray(g.exterior.coords))
        ax.add_patch(MPoly(np.c_[P(xy)], closed=True, facecolor="none", edgecolor="#7a7a7a", hatch="////", lw=0.5, zorder=2))
    for ln in wmap.lanes.values():
        if not ln.line.intersects(win_g):
            continue
        xy = G2F(ln.xy)
        ax.plot(*P(xy), color="white", lw=0.8, ls=(0, (4, 4)), zorder=2)
    # agents of frame kf (boxes in that frame's ego frame)
    a = frames[kf]["anns"]
    b = np.asarray(a["gt_boxes"], float).reshape(-1, 7)
    for j, nm in enumerate(a["gt_names"]):
        c = box_corners(b[j])
        if np.abs(c[:, 1]).min() > SIDE + 5 or c[:, 0].min() > FWD + 5 or c[:, 0].max() < -BACK - 5:
            continue
        col = AGENT.get(nm, "#555555")
        ax.add_patch(MPoly(np.c_[P(c)], closed=True, facecolor=col, alpha=0.35, edgecolor=col, lw=1.2, zorder=4))
    ego = box_corners([0, 0, 0, 4.8, 2.1, 0, 0])
    ax.add_patch(MPoly(np.c_[P(ego + [1.46, 0])], closed=True, facecolor="black", edgecolor="black", zorder=6))
    # paths
    hum = global_to_local(of, np.array([se2(f["ego2global"])[:2] for f in frames[k0:k0 + 9]]))
    tl = lambda tr: global_to_local(of, local_to_global(o0, np.vstack([[0, 0], tr[:, :2]])))  # noqa: E731
    for tr in trajs.get("others", []):
        ax.plot(*P(tl(tr)), color="0.35", lw=0.6, alpha=0.3, zorder=5)
    ax.plot(*P(hum), color="#1a9641", lw=2.4, marker="o", ms=3, zorder=11, label="logged human")
    for lab, (tr, col, ls) in trajs["main"].items():
        ax.plot(*P(tl(tr)), color=col, lw=2.6, ls=ls, marker="o", ms=3,
                zorder=12, label=lab)
    ax.set_xlim(-SIDE, SIDE); ax.set_ylim(-BACK, FWD); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11)


def render(job):
    name, token, log, trajs, title = job
    try:
        frames = pickle.load(open(LOGS / f"{log}.pkl", "rb"))
        k0 = [f["token"] for f in frames].index(token)
        wmap = WaymoMap(str(MAPS / f"{log}.pkl"))
        fig = plt.figure(figsize=(16, 10.5))
        ims = []
        for c in ("WAYMO_FRONT_LEFT", "WAYMO_FRONT", "WAYMO_FRONT_RIGHT"):
            im = Image.open(BLOBS / frames[k0]["cams_waymo_raw"][c]["data_path"]).convert("RGB")
            ims.append(im.resize((640, int(im.height * 640 / im.width))))
        h = max(i.height for i in ims)
        strip = Image.new("RGB", (1920, h))
        for k, im in enumerate(ims):
            strip.paste(im, (k * 640, 0))
        axc = fig.add_axes([0.0, 0.63, 1.0, 0.31]); axc.imshow(strip); axc.axis("off")
        for k, kf in enumerate((k0, min(k0 + 4, len(frames) - 1))):
            ax = fig.add_axes([0.06 + 0.47 * k, 0.02, 0.42, 0.59])
            bev(ax, frames, k0, kf, wmap, trajs, f"t = {0.5 * (kf - k0):+.1f} s")
            if k == 0:
                ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
        fig.suptitle(title, fontsize=10, y=0.995, va="top")
        fig.savefig(OUT / f"{name}.png", dpi=80)
        plt.close(fig)
        return name, None
    except Exception as e:  # noqa: BLE001
        import traceback
        return name, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-shared", type=int, default=4)
    ap.add_argument("--paper-dir", default=str(W / "results/paper_v2"), help="where failures.csv is; renders go to <dir>/qualitative")
    a = ap.parse_args()
    global OUT
    OUT = Path(a.paper_dir) / "qualitative"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    F = pd.read_csv(Path(a.paper_dir) / "failures.csv")
    Z = {}
    for p, d in DUMPS.items():
        z = np.load(W / "dumps" / f"{d}.npz")
        Z[p] = (z, {t: i for i, t in enumerate(z["token"])}, list(z["metrics"]))
    av = np.load(W / "results/autovla/replay_autovla_waymo_val_greedy.npz", allow_pickle=True)
    av_idx = {t: i for i, t in enumerate(av["tokens"])}
    logs = pd.read_csv(W / "data/criticality/waymo_val_features_v2.csv", usecols=["token", "log_name", "speed0"]).set_index("token")

    def executed(p, t):
        if p == "AutoVLA":
            i = av_idx[t]
            return av["proposals"][i, int(av["chosen"][i])]
        z, idx, _ = Z[p]
        i = idx[t]
        return z["proposals"][i, int(z["chosen"][i])]

    def cand_traj(p, t, mode):
        z, idx, m = Z[p]
        i = idx[t]
        sub, sc = z["sim_sub"][i], z["scored"][i]
        safe = (sub[:, m.index(SAFE[0])] == 1) & (sub[:, m.index(SAFE[1])] == 1) & (sub[:, m.index(SAFE[2])] == 1) & sc
        own = np.where(sc, z["own_score"][i], -np.inf)
        ex = int(z["chosen"][i])
        w = why(*sub[ex, [m.index(s) for s in SAFE]])
        main = {f"{p} executed (PDMS {z['sim_final'][i, ex]:.2f}; {w})": (z["proposals"][i, ex], "#d7191c", "-")}
        if mode == "selection" and safe.any():
            b = int(np.argmax(np.where(safe, own, -np.inf)))
            main[f"best-ranked safe candidate (own rank {int(1 + (own > own[b]).sum())}, PDMS {z['sim_final'][i, b]:.2f})"] = \
                (z["proposals"][i, b], "#2c7bb6", "--")
        others = [z["proposals"][i, j] for j in np.flatnonzero(sc) if j != ex]
        return dict(main=main, others=others)

    jobs, cases = [], []
    for p in DUMPS:  # A
        for fam in ("longitudinal", "crossing", "proximity"):
            pool = F[(F.planner == p) & (F.attribution == "selection") & F.family.fillna("").str.contains(fam)]
            if len(pool):
                r = pool.iloc[rng.integers(len(pool))]
                name = f"A_{p.replace('-', '')}_{fam}_{r.token}"
                cases.append(dict(case=name, type="A selection failure", planner=p, family=r.family, token=r.token,
                                  log=r.log, why=r.why, safe_rank=r.safe_rank, PDMS=r.PDMS, safe_PDMS=r.safe_PDMS,
                                  speed0=r.speed0, n_pool=len(pool)))
                jobs.append((name, r.token, r.log, cand_traj(p, r.token, "selection"),
                             f"[A] {p} selection failure, {r.family} scene {r.token}  |  executed: {r.why}  |  ego speed {r.speed0:.1f} m/s"))
    pool = F[(F.planner == "DiffusionDrive") & (F.attribution == "proposal")]  # B
    for r in pool.iloc[rng.permutation(len(pool))[:3]].itertuples():
        name = f"B_DiffusionDrive_proposal_{r.token}"
        cases.append(dict(case=name, type="B proposal failure", planner="DiffusionDrive", family=r.family, token=r.token,
                          log=r.log, why=r.why, PDMS=r.PDMS, speed0=r.speed0, n_pool=len(pool)))
        jobs.append((name, r.token, r.log, cand_traj("DiffusionDrive", r.token, "proposal"),
                     f"[B] DiffusionDrive proposal failure (no strictly safe mode among 20), {r.family} scene {r.token}  |  {r.why}"))
    cnt = F.groupby("token").planner.nunique()  # C
    shared = sorted(cnt[cnt == 4].index)
    for t in list(rng.permutation(shared))[: a.max_shared]:
        main = {f"{p} ({F[(F.token == t) & (F.planner == p)].why.iloc[0]})": (executed(p, t), COL[p], "-") for p in PLANNERS}
        r = F[F.token == t].iloc[0]
        name = f"C_shared_{t}"
        cases.append(dict(case=name, type="C all four fail", planner="all", family=r.family, token=t, log=r.log,
                          why="; ".join(f"{p}: {F[(F.token == t) & (F.planner == p)].why.iloc[0]}" for p in PLANNERS),
                          speed0=r.speed0, n_pool=len(shared)))
        jobs.append((name, t, r.log, dict(main=main), f"[C] all four planners fail, {r.family} scene {t}  |  ego speed {r.speed0:.1f} m/s"))
    # D: unflagged scene types removed by NAVSIM's curation
    Wd = pd.read_csv(W / "results/diag/missed_failures_context_wide.csv")
    len_ = pd.read_csv(W / "data/criticality/waymo_val_tiers_v2.csv").set_index("token").lenient.astype(bool)
    Wd = Wd[~Wd.token.map(len_).fillna(False).astype(bool)]
    nfail = (Wd[PLANNERS] == 1).sum(axis=1)  # wide columns: 1 = strict failure
    stop = (Wd.speed0 < 0.3) & (Wd.human_disp4s < 1)
    types = {"queue": stop & (Wd.lead_gap < 8) & (Wd.lead_speed.abs() < 0.5) & (nfail >= 3),
             "follower": (Wd.speed0 >= 0.3) & (Wd.rear_thw < 1) & (nfail >= 3)}
    desc = {"queue": "human waits behind a stationary road user", "follower": "follower closer than 1 s behind the ego"}
    for k, m in types.items():
        pool = Wd[m]
        if not len(pool):
            continue
        r = pool.iloc[rng.integers(len(pool))]
        t = r.token
        res = {}
        for p in PLANNERS:
            res[p] = "fails" if r[p] == 1 else "strictly safe"
        main = {f"{p} ({res[p]})": (executed(p, t), COL[p], "-") for p in PLANNERS}
        name = f"D_{k}_{t}"
        extra = (f"lead gap {r.lead_gap:.1f} m" if k == "queue" else f"follower gap {r.rear_gap:.1f} m, THW {r.rear_thw:.2f} s")
        cases.append(dict(case=name, type=f"D unflagged {k}", planner="all", family="not critical", token=t, log=r.log_name,
                          why="; ".join(f"{p}: {res[p]}" for p in PLANNERS), speed0=r.speed0, n_pool=len(pool), note=extra))
        jobs.append((name, t, r.log_name, dict(main=main),
                     f"[D] not critical ({desc[k]}), scene {t}  |  ego speed {r.speed0:.1f} m/s, {extra}  |  {nfail[m].loc[r.name]} of 4 planners fail"))
    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    print(f"{len(F)} strict failures on the moderate tier; {len(shared)} scenes failed by all four; rendering {len(jobs)} cases", flush=True)
    with Pool(a.workers) as pl:
        for name, err in pl.imap_unordered(render, jobs):
            print(("FAILED " + name + "\n" + err) if err else ("ok " + name), flush=True)


if __name__ == "__main__":
    main()
