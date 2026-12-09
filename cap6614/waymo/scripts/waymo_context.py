"""Map context for every Waymo scene at t0 (for the matched control), same definitions as navtest's scene_context.py:
  city            Waymo location (location_phx / location_sf / location_other)
  in_intersection ego rear axle inside an intersection polygon (union of interpolating-lane polygons, waymo_map.py)
  near_crosswalk  a crosswalk polygon within 10 m of the ego
  python waymo_context.py  -> waymo/data/criticality/waymo_val_context.csv
"""
import glob, json, os, pickle, sys
from pathlib import Path
import pandas as pd, shapely
from shapely.geometry import Point
from shapely.ops import unary_union
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from waymo_map import WaymoMap, ROAD_PAD
W = Path(os.environ.get("CAP_ROOT", HERE.parents[1])) / "waymo"   # data root
D = W / "data/perception_val"
rows = []
for p in sorted(glob.glob(str(D / "navsim_logs/waymo_val/*.pkl"))):
    fr = pickle.load(open(p, "rb")); seg = fr[0]["log_name"]
    m = WaymoMap(str(D / f"maps/{seg}.pkl"))
    isec = unary_union([l.polygon.buffer(ROAD_PAD) for l in m.lanes.values() if l.interpolating])
    cw = unary_union(m.crosswalks) if m.crosswalks else None
    city = json.load(open(D / f"meta/{seg}.json"))["location"]
    for f in fr:
        E = f["ego2global"]; pt = Point(E[0, 3], E[1, 3])
        rows.append(dict(token=f["token"], city=city, in_intersection=bool(isec.contains(pt)) if not isec.is_empty else False,
                         near_crosswalk=bool(cw is not None and cw.distance(pt) <= 10.0)))
df = pd.DataFrame(rows); out = W / "data/criticality/waymo_val_context.csv"; df.to_csv(out, index=False)
print(f"wrote {len(df)} -> {out}; intersection {df.in_intersection.mean():.1%}, crosswalk {df.near_crosswalk.mean():.1%}")
