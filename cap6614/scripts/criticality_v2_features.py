"""v2 safety-criticality FEATURES for every navtest scene (Review A/B, 16 Nov 2026). Features only: thresholds and
tiers are applied separately (criticality_v2_tiers.py), so feature distributions can be inspected without any
planner result.

Logged data only (annotations + the human ego trajectory). Window: t0 .. t0 + 4 s (9 frames at 2 Hz).
New vs v1 (criticality.py, kept unchanged as the v1 definition):
  ttc3_min, ttc3_relation  constant-velocity box TTC as in v1, but projected up to 3.0 s (v1: 2.0 s)
  decel_ax_max   max ego deceleration from the LOGGED longitudinal acceleration (ego_dynamic_state[2]) [m/s^2]
  decel_fd_max   v1 finite-difference deceleration (for comparison)
  lat_acc_max    max |logged lateral acceleration| [m/s^2]
  lat_acc_near   same, but only at frames with a moving road user within 10 m of the ego box (evasive swerve)
  decel_ax_near  same for braking
  ped_min        min box distance to a pedestrian while the ego moves > 1 m/s (any pedestrian speed)
  bike_min       min box distance to a MOVING bicycle (> 0.5 m/s) while the ego moves > 1 m/s
  lat_gap_min    min lateral (sideways) gap to a moving agent that overlaps the ego longitudinally (side-by-side),
                 ego > 1 m/s
  drac_max       max deceleration-rate-to-avoid-crash to a lead vehicle in the ego corridor:
                 (v_ego - v_lead)^2 / (2 gap), closing only; clipped at 20 m/s^2
  pet_min, pet_class   post-encroachment time: min |t_ego - t_agent| over the times the ego box and an agent box
                 occupy the same ground (both trajectories linearly interpolated to 0.1 s), for CROSSING vehicles
                 and bicycles (relative heading 30-150 deg at the shared spot; a cyclist riding ahead in the
                 ego lane is following, not crossing) and for pedestrians (any heading). Agents that overlap
                 the ego at the same instant (annotation noise) and stationary agents are skipped.

  python criticality_v2_features.py --out data/criticality/navtest_features_v2.csv [--workers N]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import criticality as C  # noqa: E402  (v1 helpers: corners, polys, frame_features, relation, constants)

C.TTC_HORIZON = 3.0
DT = 0.1
T = np.round(np.arange(0, 4.0 + 1e-9, DT), 3)            # 41 samples over the 4 s window
EGO_DIAG = np.hypot(C.EGO_L, C.EGO_W)


def yaw_of(m):
    return np.arctan2(m[1, 0], m[0, 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def interp_track(ts, xs, ys, yaws):
    """Linear interpolation on T, only between consecutive observed frames (0.5 s apart)."""
    out = {}
    for k in range(len(ts) - 1):
        if abs(ts[k + 1] - ts[k] - 0.5) > 1e-6:
            continue
        sel = (T >= ts[k] - 1e-9) & (T <= ts[k + 1] + 1e-9)
        a = (T[sel] - ts[k]) / 0.5
        dyaw = wrap(yaws[k + 1] - yaws[k])
        for t, ai in zip(T[sel], a):
            out[round(float(t), 3)] = (xs[k] + ai * (xs[k + 1] - xs[k]), ys[k] + ai * (ys[k + 1] - ys[k]),
                                       yaws[k] + ai * dyaw)
    if not out:
        return None
    t = np.array(sorted(out))
    v = np.array([out[x] for x in t])
    return t, v[:, 0], v[:, 1], v[:, 2]


def pet(win):
    """Post-encroachment time between the logged ego and crossing vehicles / VRUs."""
    ft = np.arange(len(win)) * 0.5
    ex, ey, eyaw = [], [], []
    for f in win:
        m = f["ego2global"]
        yaw = yaw_of(m)
        ex.append(m[0, 3] + C.REAR_TO_CENTER * np.cos(yaw)); ey.append(m[1, 3] + C.REAR_TO_CENTER * np.sin(yaw))
        eyaw.append(yaw)
    e = interp_track(ft, np.array(ex), np.array(ey), np.unwrap(np.array(eyaw)))
    if e is None or len(e[0]) != len(T):
        return np.inf, ""
    _, ex, ey, eyaw = e
    ebox = C.polys(C.corners(ex, ey, eyaw, np.full(len(T), C.EGO_L), np.full(len(T), C.EGO_W)))
    tracks = {}
    for k, f in enumerate(win):
        a = f["anns"]
        names = np.asarray(a["gt_names"]); toks = np.asarray(a["track_tokens"])
        b = np.asarray(a["gt_boxes"], dtype=np.float64).reshape(-1, 7)
        v = np.asarray(a["gt_velocity_3d"], dtype=np.float64).reshape(-1, 3)[:, :2]
        m = f["ego2global"]; R = m[:2, :2]; yaw0 = yaw_of(m)
        for j in np.where(np.isin(names, list(C.DYN)) & (np.linalg.norm(b[:, :2], axis=1) < 60))[0]:
            g = R @ b[j, :2] + m[:2, 3]
            tr = tracks.setdefault(toks[j], dict(name=names[j], t=[], x=[], y=[], yaw=[], spd=[], l=b[j, 3], w=b[j, 4]))
            tr["t"].append(ft[k]); tr["x"].append(g[0]); tr["y"].append(g[1]); tr["yaw"].append(b[j, 6] + yaw0)
            tr["spd"].append(np.linalg.norm(v[j]))
    best, cls = np.inf, ""
    for tr in tracks.values():
        if len(tr["t"]) < 2 or max(tr["spd"]) <= 0.5:
            continue
        a = interp_track(np.array(tr["t"]), np.array(tr["x"]), np.array(tr["y"]), np.unwrap(np.array(tr["yaw"])))
        if a is None:
            continue
        at, ax_, ay, ayaw = a
        ia = np.searchsorted(T, at - 1e-9)                         # agent sample k <-> ego index ia[k]
        d = np.hypot(ex[:, None] - ax_[None], ey[:, None] - ay[None])
        near = d < (EGO_DIAG + np.hypot(tr["l"], tr["w"])) / 2
        if not near.any():
            continue
        abox = C.polys(C.corners(ax_, ay, ayaw, np.full(len(at), tr["l"]), np.full(len(at), tr["w"])))
        ie, ka = np.where(near)
        hit = shapely.intersects(ebox[ie], abox[ka])
        if not hit.any():
            continue
        ie, ka = ie[hit], ka[hit]
        dt = np.abs(T[ie] - at[ka])
        if (dt < 1e-6).any():                                      # same-instant overlap: annotation noise, skip agent
            continue
        if tr["name"] != "pedestrian":                            # vehicles AND bicycles: crossing paths only
            rel = np.abs(wrap(eyaw[ie] - ayaw[ka]))
            ok = (rel > np.pi / 6) & (rel < 5 * np.pi / 6)
            if not ok.any():
                continue
            dt = dt[ok]
        if dt.min() < best:
            best, cls = float(dt.min()), tr["name"]
    return best, cls


def scene_v2(frames, i):
    win = frames[i:i + C.FUT + 1]
    base = C.scene_features(frames, i)                             # v1 features, TTC now projected to 3.0 s
    spd = np.array([np.linalg.norm(f["ego_dynamic_state"][:2]) for f in win])
    ax = np.array([f["ego_dynamic_state"][2] for f in win], dtype=float)
    ay = np.array([f["ego_dynamic_state"][3] for f in win], dtype=float)
    ped, bike, latgap, drac = np.inf, np.inf, np.inf, 0.0
    near = np.zeros(len(win), bool)
    ego_c = C.polys(C.corners(np.array([C.REAR_TO_CENTER]), np.zeros(1), np.zeros(1),
                              np.array([C.EGO_L]), np.array([C.EGO_W])))[0]
    for k, f in enumerate(win):
        names, b, v, ev = C.frame_features(f)
        if not len(names):
            continue
        ap = C.polys(C.corners(b[:, 0], b[:, 1], b[:, 6], b[:, 3], b[:, 4]))
        dist = shapely.distance(ego_c, ap)
        sp = np.linalg.norm(v, axis=1)
        moving = sp > 0.5
        near[k] = bool((moving & (dist < 10)).any())
        if spd[k] > 1.0:
            p = names == "pedestrian"
            if p.any():
                ped = min(ped, dist[p].min())
            bk = (names == "bicycle") & moving
            if bk.any():
                bike = min(bike, dist[bk].min())
            side = moving & (np.abs(b[:, 0] - C.REAR_TO_CENTER) < (C.EGO_L + b[:, 3]) / 2)
            if side.any():
                g = np.abs(b[side, 1]) - (C.EGO_W + b[side, 4]) / 2
                latgap = min(latgap, max(0.0, g.min()))
        lead = (names == "vehicle") & (b[:, 0] > 0) & (np.abs(b[:, 1]) < (C.EGO_W + b[:, 4]) / 2) & \
               (np.abs(wrap(b[:, 6])) < np.pi / 6)
        if lead.any():
            gap = b[lead, 0] - b[lead, 3] / 2 - (C.REAR_TO_CENTER + C.EGO_L / 2)
            clos = ev[0] - v[lead, 0]
            ok = (gap > 0.5) & (clos > 0)
            if ok.any():
                drac = max(drac, float(np.min([20.0, (clos[ok] ** 2 / (2 * gap[ok])).max()])))
    p, pc = pet(win)
    decel = -ax
    return dict(
        token=base["token"], log_name=base["log_name"], ttc3_min=base["ttc_min"], ttc3_relation=base["ttc_relation"],
        ttc3_class=base["ttc_class"], decel_ax_max=float(decel.max()), decel_fd_max=base["decel_max"],
        decel_ax_near=float(decel[near].max()) if near.any() else 0.0,
        lat_acc_max=float(np.abs(ay).max()), lat_acc_near=float(np.abs(ay[near]).max()) if near.any() else 0.0,
        ped_min=ped, bike_min=bike, lat_gap_min=latgap, drac_max=drac, pet_min=p, pet_class=pc,
        speed0=base["speed0"], n_dyn_20m=base["n_dyn_20m"], command=base["command"])


def do_log(args):
    log, tokens = args
    frames = C.pickle_load(C.DATA / f"navsim_logs/test/{log}.pkl")
    pos = {f["token"]: k for k, f in enumerate(frames)}
    return [scene_v2(frames, pos[t]) for t in tokens if t in pos and pos[t] + C.FUT < len(frames)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-logs", type=int, default=0, help="debug: only the first N logs")
    a = ap.parse_args()
    sf = yaml.safe_load(open(C.FILTER))
    toks = set(sf["tokens"])
    jobs = []
    for log in sf["log_names"][: a.max_logs or None]:
        frames = C.pickle_load(C.DATA / f"navsim_logs/test/{log}.pkl")
        t = [f["token"] for f in frames if f["token"] in toks]
        if t:
            jobs.append((log, t))
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(do_log, jobs), 1):
            rows += r
            if k % 10 == 0:
                print(f"{k}/{len(jobs)} logs, {len(rows)} scenes", flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} scenes -> {a.out}")


if __name__ == "__main__":
    main()
