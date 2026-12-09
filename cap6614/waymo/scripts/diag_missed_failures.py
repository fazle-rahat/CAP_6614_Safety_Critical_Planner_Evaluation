"""What do the planners run into in Waymo scenes the miner does NOT flag?

For every human-feasible Waymo scene (all of them, so flagged and unflagged scenes can be compared), from the logs:
  context   ego speed at t0, logged ego displacement over 4 s, rear follower (same lane, behind: gap and time
            headway THW = gap / ego speed), in-path lead at t0 (straight ego-width corridor ahead: gap and speed),
            number of moving agents crossing the 20 m ahead of the ego during the window
  partner   per planner, the agent its EXECUTED trajectory comes closest to (box-to-box, time-aligned at the 8 future
            poses, agents at their logged positions = the non-reactive replay the scorer uses), with the agent's
            class, its relation at t0 (lead / follower / crossing / oncoming / side / vru) and whether it is static.

  [DIAG_DATASET=navtest] python diag_missed_failures.py [--workers 16]
Output: waymo/results/diag/missed_failures_scenes.csv (one row per scene) and _partners.csv (one row per scene x planner)
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))  # criticality.py
import criticality as C  # noqa: E402

XP = XP_ROOT
DSET = {
    "waymo": dict(logs=W / "data/perception_val/navsim_logs/waymo_val",
                  plan={"Drive-JEPA": W / "dumps/drivejepa_waymo_val.npz", "WoTE": W / "dumps/wote_waymo_val.npz",
                        "DiffusionDrive": W / "dumps/diffusiondrive_waymo_val.npz",
                        "AutoVLA": W / "results/autovla/replay_autovla_waymo_val_greedy.npz"},
                  feats=W / "data/criticality/waymo_val_features_v2.csv",
                  universe=W / "data/criticality/waymo_val_human_feasible.csv", out=W / "results/diag", prefix="missed_failures"),
    "navtest": dict(logs=Path(os.environ.get("OPENSCENE_DATA_ROOT", "")) / "navsim_logs/test",
                    plan={"Drive-JEPA": XP / "dumps/drivejepa_navtest.npz", "WoTE": XP / "dumps/wote_navtest.npz",
                          "DiffusionDrive": XP / "dumps/diffusiondrive_navtest.npz",
                          "AutoVLA": XP / "results/autovla/replay_autovla_navtest_greedy.npz"},
                    feats=W.parent / "data/criticality/navtest_features_v2.csv", universe=None,
                    out=W.parent / "results/diag", prefix="navtest_context"),
}
DATASET = os.environ.get("DIAG_DATASET", "waymo")
LOGS = DSET[DATASET]["logs"]
PLAN = DSET[DATASET]["plan"]
REAR = C.REAR_TO_CENTER - C.EGO_L / 2          # ego rear bumper x (rear-axle frame)
FRONT = C.REAR_TO_CENTER + C.EGO_L / 2


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_traj():
    out = {}
    for p, f in PLAN.items():
        z = np.load(f, allow_pickle=True)
        tok = z["token"] if "token" in z.files else z["tokens"]
        i = np.arange(len(tok))
        out[p] = dict(zip(tok, z["proposals"][i, z["chosen"]]))
    return out


TRAJ = None


def relation(b, name):
    if name in ("pedestrian", "bicycle") and name == "pedestrian":
        return "vru"
    h = abs(wrap(b[6]))
    lat = abs(b[1]) < (C.EGO_W + b[4]) / 2
    if h < np.pi / 6:
        if lat:
            return "lead" if b[0] > 0 else "follower"
        return "side_same_dir"
    if h > 5 * np.pi / 6:
        return "oncoming"
    return "crossing"


def do_log(args):
    seg, tokens = args
    frames = C.pickle_load(LOGS / f"{seg}.pkl")
    pos = {f["token"]: i for i, f in enumerate(frames)}
    rows, prow = [], []
    for t in tokens:
        i = pos[t]
        win = frames[i:i + C.FUT + 1]
        f0 = win[0]
        T0 = np.linalg.inv(np.asarray(f0["ego2global"]))
        ego_v = float(np.linalg.norm(f0["ego_dynamic_state"][:2]))
        disp = float(np.linalg.norm((T0 @ np.asarray(win[-1]["ego2global"])[:, 3])[:2]))
        a = f0["anns"]
        names = np.asarray(a["gt_names"])
        b = np.asarray(a["gt_boxes"], dtype=float).reshape(-1, 7)
        v = np.asarray(a["gt_velocity_3d"], dtype=float).reshape(-1, 3)[:, :2]
        tok = np.asarray(a["track_tokens"])
        sp = np.linalg.norm(v, axis=1) if len(v) else np.zeros(0)
        veh = names == "vehicle" if len(names) else np.zeros(0, bool)
        same = np.abs(wrap(b[:, 6])) < np.pi / 6 if len(b) else np.zeros(0, bool)
        inlane = np.abs(b[:, 1]) < (C.EGO_W + b[:, 4]) / 2 if len(b) else np.zeros(0, bool)
        # rear follower
        fol = veh & same & inlane & (b[:, 0] < 0)
        rear_gap, rear_thw, rear_closing = np.inf, np.inf, np.nan
        if fol.any():
            g = REAR - (b[fol, 0] + b[fol, 3] / 2)
            k = np.argmin(g)
            rear_gap = float(max(g[k], 0.0))
            rear_thw = rear_gap / max(float(v[fol][k, 0]), 0.1)        # follower's own headway to the ego
            rear_closing = float(v[fol][k, 0] - ego_v)
        # in-path lead (straight corridor)
        lead = veh & inlane & (b[:, 0] > 0) if len(b) else np.zeros(0, bool)
        lead_gap, lead_speed = np.inf, np.nan
        if lead.any():
            g = b[lead, 0] - b[lead, 3] / 2 - FRONT
            k = np.argmin(g)
            lead_gap, lead_speed = float(max(g[k], 0.0)), float(sp[lead][k])
        # moving agents crossing the area ahead during the window
        cross_ids = set()
        for f in win:
            Tk = T0 @ np.asarray(f["ego2global"])
            aa = f["anns"]
            nm = np.asarray(aa["gt_names"])
            bb = np.asarray(aa["gt_boxes"], dtype=float).reshape(-1, 7)
            vv = np.asarray(aa["gt_velocity_3d"], dtype=float).reshape(-1, 3)[:, :2]
            if not len(nm):
                continue
            xy = (Tk[:2, :2] @ bb[:, :2].T).T + Tk[:2, 3]
            yaw = bb[:, 6] + np.arctan2(Tk[1, 0], Tk[0, 0])
            m = (np.linalg.norm(vv, axis=1) > 0.5) & (xy[:, 0] > 0) & (xy[:, 0] < 20) & (np.abs(xy[:, 1]) < 3) & \
                (np.abs(wrap(yaw)) > np.pi / 6) & (np.abs(wrap(yaw)) < 5 * np.pi / 6)
            cross_ids.update(np.asarray(aa["track_tokens"])[m].tolist())
        rows.append(dict(token=t, log_name=seg, speed0=ego_v, human_disp4s=disp, rear_gap=rear_gap, rear_thw=rear_thw,
                         rear_closing=rear_closing, lead_gap=lead_gap, lead_speed=lead_speed, n_cross_ahead=len(cross_ids)))
        # agents' logged future boxes in the t0 frame, per future pose
        fut = []
        for k in range(1, len(win)):
            Tk = T0 @ np.asarray(win[k]["ego2global"])
            aa = win[k]["anns"]
            nm = np.asarray(aa["gt_names"])
            if not len(nm):
                fut.append(None)
                continue
            bb = np.asarray(aa["gt_boxes"], dtype=float).reshape(-1, 7)
            xy = (Tk[:2, :2] @ bb[:, :2].T).T + Tk[:2, 3]
            yaw = bb[:, 6] + np.arctan2(Tk[1, 0], Tk[0, 0])
            keep = np.isin(nm, list(C.DYN))
            fut.append((np.asarray(aa["track_tokens"])[keep], nm[keep],
                        C.polys(C.corners(xy[keep, 0], xy[keep, 1], yaw[keep], bb[keep, 3], bb[keep, 4]))))
        rel0 = {tok[j]: (relation(b[j], names[j]), names[j], float(sp[j]) < 0.5) for j in range(len(names))}
        for p in PLAN:
            tr = TRAJ[p].get(t)
            if tr is None:
                continue
            best = (np.inf, None, None)
            for k in range(min(8, len(fut))):
                if fut[k] is None:
                    continue
                x, y, h = tr[k]
                eb = C.polys(C.corners(np.array([x + C.REAR_TO_CENTER * np.cos(h)]), np.array([y + C.REAR_TO_CENTER * np.sin(h)]),
                                       np.array([h]), np.array([C.EGO_L]), np.array([C.EGO_W])))[0]
                d = shapely.distance(eb, fut[k][2])
                if len(d):
                    j = int(np.argmin(d))
                    if d[j] < best[0]:
                        best = (float(d[j]), fut[k][0][j], fut[k][1][j])
            d, ptok, pname = best
            r0 = rel0.get(ptok, ("appears_later", pname, False))
            prow.append(dict(token=t, planner=p, partner_dist=d, partner_class=pname, partner_relation=r0[0],
                             partner_static_t0=r0[2]))
    return rows, prow


def init():
    global TRAJ
    TRAJ = load_traj()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    cfg = DSET[DATASET]
    F = pd.read_csv(cfg["feats"])
    if cfg["universe"] is not None:
        F = F[F.token.isin(pd.read_csv(cfg["universe"]).token)]
    jobs = list(F.groupby("log_name").token.apply(list).items())
    R, PR = [], []
    with Pool(a.workers, initializer=init) as pool:
        for r, pr in pool.imap_unordered(do_log, jobs):
            R += r
            PR += pr
    out = cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(R).to_csv(out / f"{cfg['prefix']}_scenes.csv", index=False)
    pd.DataFrame(PR).to_csv(out / f"{cfg['prefix']}_partners.csv", index=False)
    print(len(R), "scenes", len(PR), "partner rows")
    if DATASET == "waymo":
        write_context_wide(pd.DataFrame(R), out)


WAYMO_EXPS = {"AutoVLA": "autovla_waymo_val_greedy", "DiffusionDrive": "diffusiondrive_waymo_val",
              "Drive-JEPA": "drivejepa_waymo_val", "WoTE": "wote_waymo_val"}
SAFE = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound"]


def write_context_wide(S, out):
    """One row per human-feasible Waymo scene: the log-derived scene context above, the scene's lenient flag (frozen
    tiers), and one column per planner with 1 = strict failure (NC, DAC or TTC not 1) of its executed trajectory.
    Read by plot_waymo.py (Figure W6, Table W5) and waymo_qualitative_audit.py (cases D)."""
    S = S.drop(columns=["rear_closing"]).set_index("token")
    S["lenient"] = pd.read_csv(W / "data/criticality/waymo_val_tiers_v2.csv").set_index("token").lenient.astype(bool)
    log = S.pop("log_name")
    S["log_name"] = log
    for p, e in WAYMO_EXPS.items():
        r = pd.read_csv(sorted((W / "results" / e).glob("2*.csv"))[-1], index_col=0)
        r = r[r.token != "average"].set_index("token")
        S[p] = 1.0 - (r[SAFE].astype(float) == 1).all(axis=1).astype(float).reindex(S.index)
    S.sort_index().reset_index().to_csv(out / f"{DSET[DATASET]['prefix']}_context_wide.csv", index=False)


if __name__ == "__main__":
    main()
