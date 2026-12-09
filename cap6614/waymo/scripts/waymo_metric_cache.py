"""Build NAVSIM v1.1 metric caches for the converted Waymo scenes, so the UNCHANGED NAVSIM PDM scorer
(navsim.evaluate.pdm_score) and run_pdm_score.py can score any planner on Waymo.

Per scene (token = current frame, 4 history + 10 future frames at 2 Hz, as navtest):
  * observation   : MetricCacheProcessor._interpolate_gt_observation (NAVSIM code, unchanged)
  * drivable map  : WaymoMap.drivable_geometries (lane / road / intersection / driveway polygons)
  * centerline    : lane-graph path the logged human drove (WaymoMap.route_from_path), extended 150 m
  * route lanes   : that path + same-direction neighbours
  * PDM-Closed    : NAVSIM's PDMClosedPlanner with the map look-ups replaced by the three items above
                    (WaymoPDMClosed); its trajectory is stored because PDMS normalises progress with it.

  python waymo_metric_cache.py --out <cache dir> [--workers N] [--max-logs N]
Writes <out>/<log>/unknown/<token>/metric_cache.pkl, <out>/metadata/waymo_val_metadata_node_0.csv and
<out>/route_diagnostics.csv.
"""
import argparse
import os
import pickle
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("CAP_ROOT", HERE.parents[1])) / "waymo"   # data root
sys.path.insert(0, str(HERE))
from waymo_map import WaymoMap  # noqa: E402
import waymo_patch  # noqa: E402,F401

from nuplan.common.actor_state.state_representation import StateSE2  # noqa: E402
from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig  # noqa: E402
from navsim.planning.metric_caching.metric_cache import MetricCache  # noqa: E402
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor  # noqa: E402
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath  # noqa: E402

SPLIT = "waymo_val"
DATA = W / "data/perception_val"
NUM_HIST, NUM_FUT = 4, 10
MAP_RADIUS = 100


class WaymoPDMClosed(PDMClosedPlanner):
    """PDM-Closed with route / centre line / drivable map given directly instead of looked up in a nuPlan map."""

    def set_waymo_map(self, route_lane_dict, centerline_states, drivable_map, start_lane):
        self._iteration = 0
        self._route_lane_dict = route_lane_dict
        self._waymo_centerline = centerline_states
        self._drivable_area_map = drivable_map
        self._start_lane = start_lane

    def compute_planner_trajectory(self, current_input):
        traj = self._get_closed_loop_trajectory(current_input)
        self._iteration += 1
        return traj

    def _get_starting_lane(self, ego_state):
        return self._start_lane

    def _get_discrete_centerline(self, current_lane, search_depth=30):
        return self._waymo_centerline


def make_processor(cache_path):
    proc = MetricCacheProcessor(cache_path=str(cache_path), force_feature_computation=True)
    proc._pdm_closed = WaymoPDMClosed(
        trajectory_sampling=proc._future_sampling,
        proposal_sampling=proc._proposal_sampling,
        idm_policies=BatchIDMPolicy(speed_limit_fraction=[0.2, 0.4, 0.6, 0.8, 1.0], fallback_target_velocity=15.0,
                                    min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.5, decel_max=3.0),
        lateral_offsets=[-1.0, 1.0],
        map_radius=MAP_RADIUS,
    )
    return proc


def scene_tokens(frames):
    return [frames[k]["token"] for k in range(NUM_HIST - 1, len(frames) - NUM_FUT)]


def do_log(args):
    log, out = args
    out = Path(out)
    rows, paths = [], []
    try:
        frames = pickle.load(open(DATA / f"navsim_logs/{SPLIT}/{log}.pkl", "rb"))
        wmap = WaymoMap(str(DATA / f"maps/{log}.pkl"))
        ego10 = np.load(DATA / f"meta/{log}_ego10hz.npz")
        E10 = ego10["ego2global"]
        yaw10 = np.arctan2(E10[:, 1, 0], E10[:, 0, 0])
        proc = make_processor(out)
        sf = SceneFilter(num_history_frames=NUM_HIST, num_future_frames=NUM_FUT, frame_interval=1, has_route=False)
        for k in range(NUM_HIST - 1, len(frames) - NUM_FUT):
            tok = frames[k]["token"]
            row = dict(token=tok, log_name=log, ok=False)
            try:
                scene = Scene.from_scene_dict_list(frames[k - NUM_HIST + 1: k + NUM_FUT + 1], None,
                                                   num_history_frames=NUM_HIST, num_future_frames=NUM_FUT,
                                                   sensor_config=SensorConfig.build_no_sensors())
                scenario = NavSimScenario(scene, map_root="", map_version="")
                i10 = frames[k]["waymo_frame_index_10hz"]
                path = E10[i10::2, :2, 3]
                yaw = yaw10[i10::2]
                seq, cl = wmap.route_from_path(path, yaw)
                ego = E10[i10]
                if not seq or len(cl) < 2:
                    row["reason"] = "no route"
                    rows.append(row)
                    continue
                route_ids = wmap.route_lane_ids(seq)
                toks, types, geoms = wmap.drivable_geometries(ego[0, 3], ego[1, 3], MAP_RADIUS)
                dmap = PDMDrivableMap(toks, types, np.array(geoms, dtype=object))
                start = wmap.lanes[seq[0]]
                cl_states = [StateSE2(x, y, h) for x, y, h in cl]
                proc._pdm_closed.set_waymo_map({i: wmap.lanes[i] for i in route_ids}, cl_states, dmap, start)
                planner_input, _ = proc._get_planner_inputs(scenario)
                traj = proc._pdm_closed.compute_planner_trajectory(planner_input)
                obs = proc._interpolate_gt_observation(scenario)
                fp = out / log / "unknown" / tok / "metric_cache.pkl"
                MetricCache(fp, traj, scenario.initial_ego_state, obs, PDMPath(cl_states), route_ids, dmap).dump()
                paths.append(str(fp))
                p0 = wmap.lanes[seq[0]].polygon
                from shapely.geometry import Point
                row.update(ok=True, n_route_lanes=len(seq), n_route_ids=len(route_ids),
                           centerline_m=float(PDMPath(cl_states).length), start_speed_limit=start.speed_limit_mps,
                           ego_in_start_lane=bool(p0.contains(Point(ego[0, 3], ego[1, 3]))))
            except Exception as e:  # keep going, record why
                row["reason"] = f"{type(e).__name__}: {e}"[:200]
            rows.append(row)
    except Exception:
        traceback.print_exc()
    return rows, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(W / "data/metric_cache_waymo_val"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-logs", type=int, default=0)
    a = ap.parse_args()
    logs = sorted(p.stem for p in (DATA / f"navsim_logs/{SPLIT}").glob("*.pkl"))[: a.max_logs or None]
    out = Path(a.out)
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    rows, paths = [], []
    with Pool(a.workers) as pool:
        for k, (r, p) in enumerate(pool.imap_unordered(do_log, [(l, str(out)) for l in logs]), 1):
            rows += r
            paths += p
            if k % 20 == 0:
                print(f"{k}/{len(logs)} logs, {len(paths)} caches", flush=True)
    with open(out / "metadata" / f"{SPLIT}_metadata_node_0.csv", "w") as f:
        f.write("file_name\n" + "\n".join(sorted(paths)) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(out / "route_diagnostics.csv", index=False)
    ok = df[df.ok]
    # scene filter for run_pdm_score / planners: only scenes with a cache
    sf = {"_target_": "navsim.common.dataclasses.SceneFilter", "_convert_": "all", "num_history_frames": NUM_HIST,
          "num_future_frames": NUM_FUT, "frame_interval": 1, "has_route": False, "max_scenes": None,
          "log_names": sorted(ok.log_name.unique().tolist()), "tokens": sorted(ok.token.tolist())}
    yaml.safe_dump(sf, open(W / "data/criticality/waymo_val_scene_filter.yaml", "w"), sort_keys=False)
    fails = df[~df.ok]["reason"].value_counts().head(10).to_string() if "reason" in df and (~df.ok).any() else "none"
    print(f"{len(ok)}/{len(df)} scenes cached; failures:\n{fails}")


if __name__ == "__main__":
    main()
