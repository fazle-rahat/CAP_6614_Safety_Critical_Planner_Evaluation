"""Convert one Waymo Open Dataset Perception v1.4.3 segment into NAVSIM/OpenScene layout.

Output (under --out):
  navsim_logs/<split>/<segment>.pkl         list of frame dicts at 2 Hz, OpenScene schema
  sensor_blobs/<split>/<segment>/CAM_F0|CAM_L0|CAM_R0/<token>.jpg   original Waymo JPEG bytes
  sensor_blobs/<split>/<segment>/MergedPointCloud/<token>.pcd       first-return points, 5 LiDARs
  maps/<segment>.pkl                         Waymo map features (global frame) + map_pose_offset
  meta/<segment>.json                        context (location, time of day, weather), counts
  meta/<segment>_ego10hz.npz                 full 10 Hz ego poses and timestamps

Conventions (chosen to match NAVSIM v1.1 navtest logs; see waymo/reports/waymo_miner_report_2026-12-05.md, section 1):
  * ego frame = Waymo vehicle frame (x fwd, y left, origin at rear axle) shifted down by
    Z_SHIFT = 0.35 m, because Waymo's origin is on the ground and nuPlan's is about 0.35 m up.
  * lidar2ego = identity; points and boxes are stored in that ego frame (as in navtest).
  * cameras: FRONT -> CAM_F0, FRONT_LEFT -> CAM_L0, FRONT_RIGHT -> CAM_R0. Rotation stored in
    OpenCV axes (x right, y down, z forward), like navtest's sensor2lidar_rotation.
  * agents: VEHICLE -> vehicle, PEDESTRIAN -> pedestrian, CYCLIST -> bicycle. SIGN boxes are
    left out of anns (PDM collision checks are 2D, so pole/overhead signs would be false
    obstacles); they are kept in anns_signs.
  * driving_command one-hot [left, straight, right, unknown]: derived from the logged future
    heading change (NAVSIM derives it from the route, which Waymo does not provide).
  * ego2global includes Waymo's map_pose_offset, so poses line up with the map features.
"""
import argparse
import hashlib
import json
import os
import pickle
import zlib

import numpy as np

from tfrecord_io import read_records
from waymo_open_dataset import dataset_pb2 as dp

Z_SHIFT = 0.35
STEP = 5  # 10 Hz -> 2 Hz
CAMS = {dp.CameraName.FRONT: "CAM_F0", dp.CameraName.FRONT_LEFT: "CAM_L0", dp.CameraName.FRONT_RIGHT: "CAM_R0"}
AGENT_NAMES = {1: "vehicle", 2: "pedestrian", 4: "bicycle"}
OPENCV_TO_WAYMO_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
TURN_DEG = 25.0  # heading change that counts as a turn command
CMD_HORIZON_S = 8.0  # look-ahead for the command (route-like intent, longer than the 4 s plan)


def token(seg, idx):
    return hashlib.md5(f"{seg}_{idx}".encode()).hexdigest()[:16]


def mat(t):
    return np.array(t.transform, dtype=np.float64).reshape(4, 4)


def rot_to_quat(R):
    """Rotation matrix -> quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def euler_to_rot(roll, pitch, yaw):
    """Waymo convention: R = Rz(yaw) Ry(pitch) Rx(roll); inputs broadcastable arrays."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R = np.empty(np.shape(roll) + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def decode_matrix(compressed):
    m = dp.MatrixFloat()
    m.ParseFromString(zlib.decompress(compressed))
    return np.array(m.data, dtype=np.float32).reshape(list(m.shape.dims))


def lidar_points(frame):
    """First-return points of all 5 LiDARs in the Waymo vehicle frame at frame time.

    Port of waymo_open_dataset.utils.frame_utils.convert_range_image_to_point_cloud
    (range image -> polar -> cartesian -> extrinsic; per-pixel pose for TOP).
    Returns (N, 6): x, y, z, intensity, laser_name, ring.
    """
    calibs = {c.name: c for c in frame.context.laser_calibrations}
    frame_pose = mat(frame.pose)
    world_to_vehicle = np.linalg.inv(frame_pose)
    out = []
    for laser in frame.lasers:
        if not laser.ri_return1.range_image_compressed:
            continue
        c = calibs[laser.name]
        ri = decode_matrix(laser.ri_return1.range_image_compressed)  # H, W, 4
        H, W = ri.shape[:2]
        ext = mat(c.extrinsic)
        if len(c.beam_inclinations) > 0:
            incl = np.array(c.beam_inclinations, dtype=np.float64)
        else:
            incl = c.beam_inclination_min + (np.arange(H) + 0.5) / H * (c.beam_inclination_max - c.beam_inclination_min)
        incl = incl[::-1]  # row 0 is the top beam
        az_corr = np.arctan2(ext[1, 0], ext[0, 0])
        ratios = (np.arange(W, 0, -1) - 0.5) / W
        az = (ratios * 2.0 - 1.0) * np.pi - az_corr
        rng = ri[..., 0].astype(np.float64)
        valid = rng > 0
        cos_i = np.cos(incl)[:, None]
        x = np.cos(az)[None, :] * cos_i * rng
        y = np.sin(az)[None, :] * cos_i * rng
        z = np.sin(incl)[:, None] * rng
        pts = np.stack([x, y, z], -1)  # sensor frame
        pts = pts @ ext[:3, :3].T + ext[:3, 3]  # vehicle frame at pixel time
        if laser.name == dp.LaserName.TOP and laser.ri_return1.range_image_pose_compressed:
            pp = decode_matrix(laser.ri_return1.range_image_pose_compressed).astype(np.float64)  # H, W, 6
            Rp = euler_to_rot(pp[..., 0], pp[..., 1], pp[..., 2])
            pts = np.einsum("hwij,hwj->hwi", Rp, pts) + pp[..., 3:6]  # world
            pts = pts @ world_to_vehicle[:3, :3].T + world_to_vehicle[:3, 3]
        rows = np.broadcast_to(np.arange(H)[:, None], (H, W))
        inten = np.clip(np.tanh(ri[..., 1]) * 255.0, 0, 255)
        sel = valid
        n = int(sel.sum())
        block = np.empty((n, 6), dtype=np.float64)
        block[:, :3] = pts[sel]
        block[:, 3] = inten[sel]
        block[:, 4] = laser.name
        block[:, 5] = rows[sel]
        out.append(block)
    return np.concatenate(out, 0)


def write_pcd(path, pts):
    """Binary PCD with the navtest field layout: x y z (f32) intensity lidar_info ring (u8)."""
    n = pts.shape[0]
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"), ("l", "u1"), ("r", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["i"] = pts[:, 3].astype(np.uint8)
    rec["l"] = pts[:, 4].astype(np.uint8)
    rec["r"] = pts[:, 5].astype(np.uint8)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity lidar_info ring\n"
        "SIZE 4 4 4 1 1 1\nTYPE F F F U U U\nCOUNT 1 1 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


def map_to_dict(frame):
    feats = []
    for m in frame.map_features:
        kind = m.WhichOneof("feature_data")
        d = {"id": m.id, "type": kind}
        v = getattr(m, kind)
        if kind in ("lane", "road_line", "road_edge"):
            d["polyline"] = np.array([[p.x, p.y, p.z] for p in v.polyline], dtype=np.float64)
        elif kind in ("crosswalk", "speed_bump", "driveway"):
            d["polygon"] = np.array([[p.x, p.y, p.z] for p in v.polygon], dtype=np.float64)
        elif kind == "stop_sign":
            d["lane"] = list(v.lane)
            d["position"] = np.array([v.position.x, v.position.y, v.position.z])
        if kind == "lane":
            d.update(
                speed_limit_mph=v.speed_limit_mph,
                lane_type=int(v.type),
                interpolating=v.interpolating,
                entry_lanes=list(v.entry_lanes),
                exit_lanes=list(v.exit_lanes),
                left_neighbors=[n.feature_id for n in v.left_neighbors],
                right_neighbors=[n.feature_id for n in v.right_neighbors],
                left_boundaries=[(b.lane_start_index, b.lane_end_index, b.boundary_feature_id, int(b.boundary_type)) for b in v.left_boundaries],
                right_boundaries=[(b.lane_start_index, b.lane_end_index, b.boundary_feature_id, int(b.boundary_type)) for b in v.right_boundaries],
            )
        elif kind == "road_line":
            d["line_type"] = int(v.type)
        elif kind == "road_edge":
            d["edge_type"] = int(v.type)
        feats.append(d)
    return feats


def yaw_of(T):
    return np.arctan2(T[1, 0], T[0, 0])


def convert(tfrecord, out, split, keep_frames=None):
    frames = []
    for raw in read_records(tfrecord):
        f = dp.Frame()
        f.ParseFromString(raw)
        frames.append(f)
    seg = frames[0].context.name
    n10 = len(frames)
    ts = np.array([f.timestamp_micros for f in frames], dtype=np.int64)
    offs = np.array([[f.map_pose_offset.x, f.map_pose_offset.y, f.map_pose_offset.z] for f in frames])
    poses = np.stack([mat(f.pose) for f in frames])
    poses_map = poses.copy()
    poses_map[:, :3, 3] += offs
    # ego2global in the shifted ego frame: p_global = pose @ (p_ego + [0,0,Z_SHIFT])
    shift = np.eye(4)
    shift[2, 3] = Z_SHIFT
    ego2global = poses_map @ shift

    # 10 Hz kinematics in the ego frame (central differences)
    t = ts * 1e-6
    pos = ego2global[:, :3, 3]
    vel_w = np.gradient(pos, t, axis=0)
    acc_w = np.gradient(vel_w, t, axis=0)
    yaws = np.unwrap(np.array([yaw_of(T) for T in ego2global]))
    yaw_rate = np.gradient(yaws, t)

    ctx = frames[0].context
    cam_cal = {c.name: c for c in ctx.camera_calibrations}
    feats = map_to_dict(frames[0])

    blob_root = os.path.join(out, "sensor_blobs", split, seg)
    for d in list(CAMS.values()) + ["MergedPointCloud"]:
        os.makedirs(os.path.join(blob_root, d), exist_ok=True)
    os.makedirs(os.path.join(out, "navsim_logs", split), exist_ok=True)
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)

    idxs = list(range(0, n10, STEP))
    if keep_frames is not None:
        idxs = idxs[:keep_frames]
    toks = [token(seg, i) for i in idxs]
    records = []
    n_pts = []
    for k, i in enumerate(idxs):
        f = frames[i]
        tok = toks[k]
        E = ego2global[i]
        R_e = E[:3, :3]
        v_ego = R_e.T @ vel_w[i]
        a_ego = R_e.T @ acc_w[i]
        w_ego = np.array([0.0, 0.0, yaw_rate[i]])

        # driving command from future heading change (route proxy)
        j = min(n10 - 1, i + int(CMD_HORIZON_S * 10))
        if j - i < 20:  # fewer than 2 s left: unknown
            cmd_idx = 3
        else:
            dyaw = np.degrees(yaws[j] - yaws[i])
            cmd_idx = 0 if dyaw > TURN_DEG else (2 if dyaw < -TURN_DEG else 1)
        cmd = np.zeros(4, dtype=np.int64)
        cmd[cmd_idx] = 1

        cams = {}
        for im in f.images:
            if im.name not in CAMS:
                continue
            cname = CAMS[im.name]
            rel = f"{seg}/{cname}/{tok}.jpg"
            with open(os.path.join(out, "sensor_blobs", split, rel), "wb") as fh:
                fh.write(im.image)
            c = cam_cal[im.name]
            ext = mat(c.extrinsic)
            fu, fv, cu, cv, k1, k2, p1, p2, k3 = list(c.intrinsic)
            trans = ext[:3, 3].copy()
            trans[2] -= Z_SHIFT
            cams[cname] = {
                "data_path": rel,
                "sensor2lidar_rotation": ext[:3, :3] @ OPENCV_TO_WAYMO_CAM,
                "sensor2lidar_translation": trans,
                "cam_intrinsic": np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]], dtype=np.float64),
                "distortion": np.array([k1, k2, p1, p2, k3], dtype=np.float64),
                "image_size": (c.width, c.height),
            }

        pts = lidar_points(f)
        pts[:, 2] -= Z_SHIFT
        n_pts.append(len(pts))
        lrel = f"{seg}/MergedPointCloud/{tok}.pcd"
        write_pcd(os.path.join(out, "sensor_blobs", split, lrel), pts)

        boxes, names, vels, ids, signs = [], [], [], [], []
        R_inv = R_e.T
        for lab in f.laser_labels:
            b = lab.box
            box = [b.center_x, b.center_y, b.center_z - Z_SHIFT, b.length, b.width, b.height, b.heading]
            if lab.type == 3:
                signs.append(box)
                continue
            if lab.type not in AGENT_NAMES:
                continue
            md = lab.metadata
            v_glob = np.array([md.speed_x, md.speed_y, md.speed_z])  # Waymo label speeds are global-frame
            boxes.append(box)
            names.append(AGENT_NAMES[lab.type])
            vels.append(R_inv @ v_glob)
            ids.append(lab.id)
        anns = {
            "gt_boxes": np.array(boxes, dtype=np.float64).reshape(-1, 7),
            "gt_names": np.array(names, dtype="<U14"),
            "gt_velocity_3d": np.array(vels, dtype=np.float64).reshape(-1, 3),
            "instance_tokens": [hashlib.md5(x.encode()).hexdigest()[:16] for x in ids],
            "track_tokens": [hashlib.md5(x.encode()).hexdigest()[:16] for x in ids],
        }
        q = rot_to_quat(R_e)
        can_bus = np.zeros(18)
        can_bus[0:3] = E[:3, 3]
        can_bus[3:7] = q
        can_bus[7:10] = a_ego
        can_bus[10:13] = w_ego
        can_bus[13:16] = v_ego
        can_bus[16] = yaws[i]
        can_bus[17] = np.degrees(yaws[i])
        records.append(
            {
                "token": tok,
                "frame_idx": k,
                "timestamp": int(ts[i]),
                "log_name": seg,
                "log_token": hashlib.md5(seg.encode()).hexdigest()[:16],
                "scene_name": f"{seg}-scene",
                "scene_token": hashlib.md5((seg + "scene").encode()).hexdigest()[:16],
                "map_location": f"waymo-{ctx.stats.location}",
                "roadblock_ids": [],
                "vehicle_name": "waymo",
                "can_bus": can_bus,
                "lidar_path": lrel,
                "lidar2ego_translation": np.zeros(3),
                "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
                "ego2global_translation": E[:3, 3].copy(),
                "ego2global_rotation": q,
                "ego_dynamic_state": [float(v_ego[0]), float(v_ego[1]), float(a_ego[0]), float(a_ego[1])],
                "traffic_lights": [],
                "driving_command": cmd,
                "cams": cams,
                "sample_prev": toks[k - 1] if k > 0 else None,
                "sample_next": toks[k + 1] if k + 1 < len(toks) else None,
                "ego2global": E.copy(),
                "lidar2ego": np.eye(4),
                "lidar2global": E.copy(),
                "anns": anns,
                "anns_signs": np.array(signs, dtype=np.float64).reshape(-1, 7),
                "occ_gt_final_path": None,
                "flow_gt_final_path": None,
                "waymo_frame_index_10hz": i,
            }
        )

    with open(os.path.join(out, "navsim_logs", split, f"{seg}.pkl"), "wb") as fh:
        pickle.dump(records, fh)
    with open(os.path.join(out, "maps", f"{seg}.pkl"), "wb") as fh:
        pickle.dump({"segment": seg, "features": feats, "map_pose_offset_10hz": offs, "frame": "global (Waymo map frame)"}, fh)
    np.savez_compressed(
        os.path.join(out, "meta", f"{seg}_ego10hz.npz"), timestamp=ts, ego2global=ego2global, pose_raw=poses, map_pose_offset=offs
    )
    meta = {
        "segment": seg,
        "source": os.path.basename(tfrecord),
        "location": ctx.stats.location,
        "time_of_day": ctx.stats.time_of_day,
        "weather": ctx.stats.weather,
        "n_frames_10hz": n10,
        "n_frames_2hz": len(records),
        "n_map_features": len(feats),
        "mean_lidar_points": float(np.mean(n_pts)),
        "z_shift": Z_SHIFT,
    }
    with open(os.path.join(out, "meta", f"{seg}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tfrecord")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="waymo_val")
    ap.add_argument("--keep-frames", type=int, default=None, help="debug: only the first N 2 Hz frames")
    a = ap.parse_args()
    print(json.dumps(convert(a.tfrecord, a.out, a.split, a.keep_frames)))
