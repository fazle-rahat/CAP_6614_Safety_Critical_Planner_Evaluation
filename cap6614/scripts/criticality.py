"""Model-independent safety-criticality features for every navtest scene (research_plan.md Sec. 6.2).

Everything is computed from the logged data only (annotations + the human ego trajectory), never from a planner.
Window: the decision frame t0 (scene token) and the 8 logged future frames (4 s at 2 Hz), i.e. the planning horizon.

Per scene:
  ttc_min        min time-to-collision [s] between the ego box and any moving road user (vehicle, pedestrian,
                 bicycle), both projected at constant velocity for up to TTC_HORIZON s, evaluated at every window
                 frame. Only counted while the ego moves (>0.5 m/s) and with the contact point ahead of the ego's
                 rear axle; pairs already overlapping at dt=0 (annotation noise) are skipped.
  ttc_class/ttc_relation   class of that agent and its relation: lead | oncoming | crossing | vru
  gap_min        min box-to-box distance [m] to any moving agent (speed > 0.5 m/s) in the window
  vru_min        min box-to-box distance [m] to a pedestrian/bicycle while the ego moves > 1 m/s
  decel_max      max ego deceleration [m/s^2] (finite difference of logged speed over 0.5 s)
  lat_acc_max    max |lateral acceleration| [m/s^2] (logged)
  heading_change |ego heading change| over 4 s [deg];  command: left/straight/right/unknown at t0
  n_dyn_20m      moving agents within 20 m at t0;  speed0  ego speed at t0 [m/s]

Usage: python criticality.py --out data/criticality/navtest_features.csv [--workers N]
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml

DATA = Path(os.environ["OPENSCENE_DATA_ROOT"])
FILTER = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
# nuPlan ego (Chrysler Pacifica); ego pose = rear axle
EGO_L, EGO_W, REAR_TO_CENTER = 5.176, 2.297, 1.461
DYN = {"vehicle", "pedestrian", "bicycle"}
VRU = {"pedestrian", "bicycle"}
TTC_HORIZON, TTC_STEP, FUT = 2.0, 0.1, 8
CMD = {0: "left", 1: "straight", 2: "right", 3: "unknown"}


def corners(cx, cy, yaw, l, w):
    """(N,) arrays -> (N,4,2) box corners."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([1, 1, -1, -1]) * 0.5
    dy = np.array([1, -1, -1, 1]) * 0.5
    x = cx[:, None] + dx * l[:, None] * c[:, None] - dy * w[:, None] * s[:, None]
    y = cy[:, None] + dx * l[:, None] * s[:, None] + dy * w[:, None] * c[:, None]
    return np.stack([x, y], -1)


def polys(cs):
    return shapely.polygons(np.concatenate([cs, cs[:, :1]], 1))


def frame_features(f):
    """Everything in this frame's ego coordinates (rear axle at origin, x forward)."""
    a = f["anns"]
    names = np.asarray(a["gt_names"])
    b = np.asarray(a["gt_boxes"], dtype=np.float64).reshape(-1, 7)
    v = np.asarray(a["gt_velocity_3d"], dtype=np.float64).reshape(-1, 3)[:, :2]
    keep = np.isin(names, list(DYN)) & (np.linalg.norm(b[:, :2], axis=1) < 50)
    ev = np.asarray(f["ego_dynamic_state"][:2], dtype=np.float64)
    return names[keep], b[keep], v[keep], ev


def relation(name, yaw_rel):
    if name in VRU:
        return "vru"
    d = abs((yaw_rel + np.pi) % (2 * np.pi) - np.pi)
    return "lead" if d < np.pi / 6 else ("oncoming" if d > 5 * np.pi / 6 else "crossing")


def scene_features(frames, i):
    win = frames[i:i + FUT + 1]
    ego0 = polys(corners(np.array([REAR_TO_CENTER]), np.zeros(1), np.zeros(1), np.array([EGO_L]), np.array([EGO_W])))[0]
    ttc_min, ttc_cls, ttc_rel = np.inf, "", ""
    gap_min, vru_min = np.inf, np.inf
    for f in win:
        names, b, v, ev = frame_features(f)
        if not len(names):
            continue
        speed_e = np.linalg.norm(ev)
        ap = polys(corners(b[:, 0], b[:, 1], b[:, 6], b[:, 3], b[:, 4]))
        dist = shapely.distance(ego0, ap)
        moving = np.linalg.norm(v, axis=1) > 0.5
        if moving.any():
            gap_min = min(gap_min, dist[moving].min())
        vm = np.isin(names, list(VRU))
        if speed_e > 1.0 and vm.any():
            vru_min = min(vru_min, dist[vm].min())
        if speed_e <= 0.5:
            continue
        cand = moving & (dist > 0) & (dist < speed_e * TTC_HORIZON + np.linalg.norm(v, axis=1) * TTC_HORIZON + 1)
        if not cand.any():
            continue
        idx = np.where(cand)[0]
        for dt in np.arange(TTC_STEP, TTC_HORIZON + 1e-9, TTC_STEP):
            if dt >= ttc_min:
                break
            e = polys(corners(np.array([REAR_TO_CENTER + ev[0] * dt]), np.array([ev[1] * dt]), np.zeros(1),
                              np.array([EGO_L]), np.array([EGO_W])))[0]
            ac = polys(corners(b[idx, 0] + v[idx, 0] * dt, b[idx, 1] + v[idx, 1] * dt, b[idx, 6], b[idx, 3], b[idx, 4]))
            hit = shapely.intersects(e, ac)
            ahead = (b[idx, 0] + v[idx, 0] * dt) > 0
            h = np.where(hit & ahead)[0]
            if len(h):
                k = idx[h[np.argmin(dist[idx[h]])]]
                ttc_min, ttc_cls, ttc_rel = dt, names[k], relation(names[k], b[k, 6])
                break
    spd = np.array([np.linalg.norm(f["ego_dynamic_state"][:2]) for f in win])
    decel = np.max(-(np.diff(spd)) / 0.5) if len(spd) > 1 else 0.0
    lat = np.max([abs(f["ego_dynamic_state"][3]) for f in win])
    h = [np.arctan2(f["ego2global"][1, 0], f["ego2global"][0, 0]) for f in (win[0], win[-1])]
    dh = abs((h[1] - h[0] + np.pi) % (2 * np.pi) - np.pi)
    names0, b0, v0, _ = frame_features(win[0])
    n_dyn = int(((np.linalg.norm(b0[:, :2], axis=1) < 20) & (np.linalg.norm(v0, axis=1) > 0.5)).sum()) if len(b0) else 0
    return dict(token=frames[i]["token"], log_name=frames[i]["log_name"], map=frames[i]["map_location"],
                ttc_min=ttc_min, ttc_class=ttc_cls, ttc_relation=ttc_rel, gap_min=gap_min, vru_min=vru_min,
                decel_max=float(decel), lat_acc_max=float(lat), heading_change=float(np.degrees(dh)),
                command=CMD.get(int(np.argmax(frames[i]["driving_command"])), "unknown"),
                n_dyn_20m=n_dyn, speed0=float(spd[0]))


def do_log(args):
    log, tokens = args
    frames = pickle_load(DATA / f"navsim_logs/test/{log}.pkl")
    pos = {f["token"]: k for k, f in enumerate(frames)}
    return [scene_features(frames, pos[t]) for t in tokens if t in pos and pos[t] + FUT < len(frames)]


def pickle_load(p):
    import pickle
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    sf = yaml.safe_load(open(FILTER))
    toks = set(sf["tokens"])
    jobs = []
    for log in sf["log_names"]:
        frames = pickle_load(DATA / f"navsim_logs/test/{log}.pkl")
        t = [f["token"] for f in frames if f["token"] in toks]
        if t:
            jobs.append((log, t))
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(do_log, jobs), 1):
            rows += r
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} logs, {len(rows)} scenes", flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} scenes (expected {len(toks)}) -> {a.out}")


if __name__ == "__main__":
    main()
