"""Import before building NAVSIM scenes from converted Waymo logs. The NAVSIM devkit itself is not edited.

1. Map: NAVSIM's Scene eagerly loads a nuPlan map by name and rejects any other name. Waymo scenes carry
   map_location "waymo-<location>"; for those, scene.map_api is None. Scoring does not need it, because the
   Waymo metric caches already hold the drivable area, route and centre line (waymo_metric_cache.py).
2. Cameras: Waymo logs hold only CAM_F0 / CAM_L0 / CAM_R0 (FRONT / FRONT_LEFT / FRONT_RIGHT), but NAVSIM's
   Cameras needs all eight nuPlan keys. Missing cameras become empty Camera() objects, as NAVSIM does for any
   camera a planner does not request. A planner that REQUESTS a missing camera gets an error, never a blank.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

from navsim.common.dataclasses import Camera, Cameras, Scene

_orig_build_map_api = Scene._build_map_api.__func__


def _build_map_api(cls, map_name):
    if str(map_name).startswith("waymo-"):
        return None
    return _orig_build_map_api(cls, map_name)


Scene._build_map_api = classmethod(_build_map_api)

_orig_from_camera_dict = Cameras.from_camera_dict.__func__
ALL_CAMS = ("CAM_F0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_R0", "CAM_R1", "CAM_R2", "CAM_B0")


# Opt-in placeholders (env WAYMO_PLACEHOLDER_CAMS="cam_b0"): a black 1080x1920 image with nuPlan's rear-camera
# calibration. Needed for Drive-JEPA only: its BEV builder lists [b0, f0, l0, r0], SKIPS cameras without an image,
# and the model then takes lidar2img[:, 1] as the front camera. Without b0 that index would silently be CAM_L0.
# The model uses neither the b0 image nor its projection (camera_feature_1/2 are CAM_F0 crops).
PLACEHOLDER_CAMS = {c.strip() for c in os.environ.get("WAYMO_PLACEHOLDER_CAMS", "").split(",") if c.strip()}
_B0 = dict(
    sensor2lidar_rotation=np.array([[0.0049, 0.0034, -1.0], [1.0, -0.0072, 0.0049], [-0.0072, -1.0, -0.0034]]),
    sensor2lidar_translation=np.array([-0.4866, -0.0006, 1.4863]),
    intrinsics=np.array([[1545.0, 0, 960.0], [0, 1545.0, 560.0], [0, 0, 1]]),
    distortion=np.array([-0.3561, 0.1725, -0.0021, 0.0005, -0.0523]),
)


# Camera variant (env WAYMO_CAM_MODE): "virtual" (default) = the virtual nuPlan-rig images in CAM_F0/L0/R0
# (virtual_cams.py); "crop" = sensitivity variant: the RAW Waymo FRONT / FRONT_LEFT / FRONT_RIGHT image centre-cropped
# from 1920x1280 to nuPlan's 1920x1080 (rows 100..1179), with Waymo's own calibration (principal point shifted by
# the crop). Same image size as nuPlan, no black areas, but Waymo's narrower lens and +-45 deg side cameras.
CAM_MODE = os.environ.get("WAYMO_CAM_MODE", "virtual")
RAW_NAME = {"CAM_F0": "WAYMO_FRONT", "CAM_L0": "WAYMO_FRONT_LEFT", "CAM_R0": "WAYMO_FRONT_RIGHT"}
_raw_calib = {}


def _crop_camera(blobs: Path, cam: str, spec):
    seg = spec["data_path"].split("/")[0]
    if seg not in _raw_calib:
        import pickle
        logp = blobs.parent.parent / "navsim_logs" / blobs.name / f"{seg}.pkl"
        _raw_calib[seg] = pickle.load(open(logp, "rb"))[0]["cams_waymo_raw"]
    raw = _raw_calib[seg][RAW_NAME[cam]]
    img = np.array(Image.open(blobs / spec["data_path"].replace(f"/{cam}/", f"/{RAW_NAME[cam]}/")))
    top = (img.shape[0] - 1080) // 2
    K = np.array(raw["cam_intrinsic"], dtype=np.float64).copy()
    K[1, 2] -= top
    return Camera(image=img[top:top + 1080], sensor2lidar_rotation=raw["sensor2lidar_rotation"],
                  sensor2lidar_translation=raw["sensor2lidar_translation"], intrinsics=K, distortion=raw["distortion"])


def _from_camera_dict(cls, sensor_blobs_path: Path, camera_dict, sensor_names):
    missing = [c for c in ALL_CAMS if c not in camera_dict]
    if not missing:
        return _orig_from_camera_dict(cls, sensor_blobs_path, camera_dict, sensor_names)
    asked = [c.lower() for c in missing if c.lower() in sensor_names and c.lower() not in PLACEHOLDER_CAMS]
    if asked:
        raise KeyError(f"Waymo logs have no {asked}; only CAM_F0/CAM_L0/CAM_R0 were converted")
    data = {}
    for c in ALL_CAMS:
        spec = camera_dict.get(c)
        if spec is None and c.lower() in sensor_names and c.lower() == "cam_b0":
            data[c.lower()] = Camera(image=np.zeros((1080, 1920, 3), np.uint8), **_B0)
        elif spec is not None and c.lower() in sensor_names and CAM_MODE == "crop":
            data[c.lower()] = _crop_camera(Path(sensor_blobs_path), c, spec)
        elif spec is not None and c.lower() in sensor_names:
            data[c.lower()] = Camera(
                image=np.array(Image.open(Path(sensor_blobs_path) / spec["data_path"])),
                sensor2lidar_rotation=spec["sensor2lidar_rotation"],
                sensor2lidar_translation=spec["sensor2lidar_translation"],
                intrinsics=spec["cam_intrinsic"],
                distortion=spec["distortion"],
            )
        else:
            data[c.lower()] = Camera()
    return Cameras(**data)


Cameras.from_camera_dict = classmethod(_from_camera_dict)

# 3. NavSimScenario.map_api (asked for by MetricCacheProcessor._get_planner_inputs): None for Waymo scenes.
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario  # noqa: E402

_orig_scenario_map_api = NavSimScenario.map_api.fget


def _scenario_map_api(self):
    if str(self._map_name).startswith("waymo-"):
        return None
    return _orig_scenario_map_api(self)


NavSimScenario.map_api = property(_scenario_map_api)
