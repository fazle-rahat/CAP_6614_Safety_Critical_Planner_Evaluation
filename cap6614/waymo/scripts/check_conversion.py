"""Visual check of a converted segment: LiDAR projected into CAM_F0/L0/R0 and a BEV with
points, agent boxes and map polylines. Uses NAVSIM's own PCD reader."""
import argparse, glob, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--split", default="waymo_val")
ap.add_argument("--frame", type=int, default=10); ap.add_argument("--out", required=True); a = ap.parse_args()
log = sorted(glob.glob(f"{a.root}/navsim_logs/{a.split}/*.pkl"))[0]
fr = pickle.load(open(log, "rb"))[a.frame]
seg = fr["log_name"]
blob = f"{a.root}/sensor_blobs/{a.split}"
pc = LidarPointCloud.from_buffer(open(f"{blob}/{fr['lidar_path']}", "rb").read(), "pcd").points  # (6, N)
xyz = pc[:3].T
fig, axes = plt.subplots(1, 4, figsize=(28, 6))
for ax, cname in zip(axes[:3], ["CAM_L0", "CAM_F0", "CAM_R0"]):
    c = fr["cams"][cname]; img = np.asarray(Image.open(f"{blob}/{c['data_path']}"))
    R, t, K = c["sensor2lidar_rotation"], c["sensor2lidar_translation"], c["cam_intrinsic"]
    pc_cam = (xyz - t) @ R  # lidar -> camera (OpenCV)
    m = pc_cam[:, 2] > 1
    uv = pc_cam[m] @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
    ax.imshow(img); ax.scatter(uv[ok, 0], uv[ok, 1], c=np.log(pc_cam[m][ok, 2]), s=0.3, cmap="jet"); ax.set_title(cname); ax.axis("off")
ax = axes[3]
sel = np.abs(xyz[:, :2]).max(1) < 50
ax.scatter(xyz[sel, 0], xyz[sel, 1], s=0.05, c="0.6")
mp = pickle.load(open(f"{a.root}/maps/{seg}.pkl", "rb"))
G2E = np.linalg.inv(fr["ego2global"])
col = {"lane": "tab:blue", "road_edge": "k", "road_line": "tab:orange", "crosswalk": "tab:green", "driveway": "tab:purple"}
for f in mp["features"]:
    P = f.get("polyline", f.get("polygon"))
    if P is None or len(P) == 0: continue
    Pe = P @ G2E[:3, :3].T + G2E[:3, 3]
    ax.plot(Pe[:, 0], Pe[:, 1], lw=0.6, c=col.get(f["type"], "y"))
for b, n, v in zip(fr["anns"]["gt_boxes"], fr["anns"]["gt_names"], fr["anns"]["gt_velocity_3d"]):
    x, y, _, l, w, _, h = b; c_, s_ = np.cos(h), np.sin(h)
    corn = np.array([[l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2], [l/2, w/2]]) @ np.array([[c_, s_], [-s_, c_]]) + [x, y]
    ax.plot(corn[:, 0], corn[:, 1], c="r" if n == "vehicle" else "m", lw=1)
    ax.arrow(x, y, v[0] * 0.5, v[1] * 0.5, color="r", width=0.05)
ax.plot([0], [0], "g^", ms=10); ax.set_xlim(-50, 50); ax.set_ylim(-50, 50); ax.set_aspect("equal")
ax.set_title(f"BEV ego frame | cmd {fr['driving_command']} v={fr['ego_dynamic_state'][0]:.1f} m/s")
plt.tight_layout(); plt.savefig(a.out, dpi=70); print("saved", a.out, "points", xyz.shape, "z p5/p50", np.percentile(xyz[:, 2], [5, 50]))
