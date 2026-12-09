"""Render virtual nuPlan cameras (CAM_F0 / CAM_L0 / CAM_R0) from Waymo FRONT / FRONT_LEFT / FRONT_RIGHT.

The NAVSIM planners were trained on nuPlan's camera rig: 1920x1080, f = 1545 px, nuPlan lens distortion, front
camera pitched ~1.4 deg down, side cameras at +-55 deg. Waymo's front camera is narrower (f = 2059 px,
1920x1280) and its side-front cameras point at +-45 deg. Each virtual-camera pixel is undistorted with the nuPlan
lens, turned into a viewing ray in the ego frame, and looked up in whichever Waymo camera sees that ray closest
to its own optical axis (rotation-only model: the Waymo cameras sit within ~0.1 m of each other, so parallax is
negligible except for very close objects). Rays no Waymo camera sees stay black.

Reference rig = median navtest calibration (CAM_F0 yaw -0.02 / pitch 1.45 / roll -0.50 deg, CAM_L0 54.98 /
0.74 / -1.03, CAM_R0 -55.46 / 0.28 / 0.84; ZYX Euler, camera x forward, y left, z up). Camera positions keep the
Waymo mounting (about 0.25 m higher above the ground than nuPlan's; not correctable by a rotation).

  python virtual_cams.py [--root waymo/data/perception_val] [--logs-from i --logs-to j]

For every log: raw images move to WAYMO_FRONT / WAYMO_FRONT_LEFT / WAYMO_FRONT_RIGHT (no copy), virtual images are
written to CAM_F0 / CAM_L0 / CAM_R0, and the log pickle's cams entries are updated (raw calibration kept under
cams_waymo_raw). Idempotent: a log whose pickle already has cams_waymo_raw is skipped.
"""
import argparse
import glob
import os
import pickle

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

W_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "perception_val")
SPLIT = "waymo_val"
OPENCV_TO_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)  # opencv axes -> (fwd, left, up)
NU_K = np.array([[1545.0, 0, 960.0], [0, 1545.0, 560.0], [0, 0, 1]])
NU_D = np.array([-0.3561, 0.1725, -0.0021, 0.0005, -0.0523])
NU_SIZE = (1920, 1080)
NU_YPR = {"CAM_F0": (-0.0151, 1.4496, -0.5020), "CAM_L0": (54.9799, 0.7369, -1.0292), "CAM_R0": (-55.4583, 0.2829, 0.8433)}
RAW = {"CAM_F0": "WAYMO_FRONT", "CAM_L0": "WAYMO_FRONT_LEFT", "CAM_R0": "WAYMO_FRONT_RIGHT"}
JPEG_QUALITY = 95


def nu_rotation(cam):
    """sensor2lidar_rotation (OpenCV axes -> ego) of the reference nuPlan camera."""
    R_cam = Rot.from_euler("ZYX", NU_YPR[cam], degrees=True).as_matrix()  # (fwd,left,up) -> ego
    return R_cam @ OPENCV_TO_CAM


def build_maps(raw_cams):
    """raw_cams: {virtual name -> waymo calib dict}. Returns {virtual: [(source, map_x, map_y, mask), ...]}."""
    u, v = np.meshgrid(np.arange(NU_SIZE[0], dtype=np.float64), np.arange(NU_SIZE[1], dtype=np.float64))
    pix = np.stack([u.ravel(), v.ravel()], -1)[:, None, :]
    und = cv2.undistortPoints(pix, NU_K, NU_D).reshape(-1, 2)  # normalized OpenCV rays
    rays_cv = np.concatenate([und, np.ones((len(und), 1))], 1)
    rays_cv /= np.linalg.norm(rays_cv, axis=1, keepdims=True)
    out = {}
    for vname in NU_YPR:
        rays_ego = rays_cv @ nu_rotation(vname).T
        best = np.full(len(rays_ego), -np.inf)
        choice = np.full(len(rays_ego), -1)
        proj = []
        for j, (sname, c) in enumerate(raw_cams.items()):
            R = c["sensor2lidar_rotation"]  # OpenCV -> ego
            rc = rays_ego @ R  # ego -> camera (OpenCV)
            front = rc[:, 2] > 1e-3
            pts, _ = cv2.projectPoints(rc[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["cam_intrinsic"], c["distortion"])
            uv = np.full((len(rc), 2), -1.0)
            uv[front] = pts.reshape(-1, 2)
            w, h = c["image_size"]
            inside = front & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
            # guard against the distortion polynomial folding back at large angles
            ang = np.arccos(np.clip(rc[:, 2], -1, 1))
            inside &= ang < np.radians(40)
            score = np.where(inside, rc[:, 2], -np.inf)  # cosine to the source optical axis
            better = score > best
            best[better] = score[better]
            choice[better] = j
            proj.append(uv)
        entries = []
        for j, sname in enumerate(raw_cams):
            m = choice == j
            if not m.any():
                continue
            mx = np.full(len(m), -1, np.float32)
            my = np.full(len(m), -1, np.float32)
            mx[m] = proj[j][m, 0]
            my[m] = proj[j][m, 1]
            entries.append((sname, mx.reshape(NU_SIZE[1], NU_SIZE[0]), my.reshape(NU_SIZE[1], NU_SIZE[0]),
                            m.reshape(NU_SIZE[1], NU_SIZE[0])))
        out[vname] = entries
    return out


def render(maps_v, images):
    img = np.zeros((NU_SIZE[1], NU_SIZE[0], 3), np.uint8)
    for sname, mx, my, m in maps_v:
        r = cv2.remap(images[sname], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        img[m] = r[m]
    return img


def do_log(pkl_path, root):
    frames = pickle.load(open(pkl_path, "rb"))
    if "cams_waymo_raw" in frames[0]:
        return "skip"
    blob = os.path.join(root, "sensor_blobs", SPLIT)
    seg = frames[0]["log_name"]
    for vname, rname in RAW.items():
        src, dst = os.path.join(blob, seg, vname), os.path.join(blob, seg, rname)
        if os.path.isdir(src) and not os.path.isdir(dst):
            os.rename(src, dst)
        os.makedirs(src, exist_ok=True)
    raw0 = {RAW[v]: dict(frames[0]["cams"][v]) for v in RAW}
    maps = build_maps(raw0)
    coverage = {v: float(sum(e[3].mean() for e in maps[v])) for v in maps}
    for fr in frames:
        raw = {}
        imgs = {}
        for vname, rname in RAW.items():
            c = dict(fr["cams"][vname])
            c["data_path"] = c["data_path"].replace(f"/{vname}/", f"/{rname}/")
            raw[rname] = c
            imgs[rname] = cv2.imread(os.path.join(blob, c["data_path"]))
        cams = {}
        for vname in NU_YPR:
            img = render(maps[vname], imgs)
            rel = f"{seg}/{vname}/{fr['token']}.jpg"
            cv2.imwrite(os.path.join(blob, rel), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            cams[vname] = {
                "data_path": rel,
                "sensor2lidar_rotation": nu_rotation(vname),
                "sensor2lidar_translation": raw[RAW[vname]]["sensor2lidar_translation"].copy(),
                "cam_intrinsic": NU_K.copy(),
                "distortion": NU_D.copy(),
                "image_size": NU_SIZE,
            }
        fr["cams_waymo_raw"] = raw
        fr["cams"] = cams
        fr["virtual_cam_coverage"] = coverage
    tmp = pkl_path + ".tmp"
    pickle.dump(frames, open(tmp, "wb"))
    os.replace(tmp, pkl_path)
    return coverage


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(W_ROOT))
    ap.add_argument("--logs-from", type=int, default=0)
    ap.add_argument("--logs-to", type=int, default=None)
    a = ap.parse_args()
    logs = sorted(glob.glob(os.path.join(a.root, "navsim_logs", SPLIT, "*.pkl")))[a.logs_from:a.logs_to]
    for k, p in enumerate(logs):
        print(k, os.path.basename(p), do_log(p, a.root), flush=True)
