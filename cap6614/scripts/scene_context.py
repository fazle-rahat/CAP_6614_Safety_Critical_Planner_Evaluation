"""Map context for every navtest scene at the decision frame t0 (for the matched control set).

  city            map_location
  in_intersection ego rear-axle position inside a nuPlan INTERSECTION polygon
  near_crosswalk  a CROSSWALK polygon within 10 m of the ego

  python scene_context.py --out data/criticality/navtest_context.csv
"""
import argparse
import os
import pickle
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

DATA = Path(os.environ["OPENSCENE_DATA_ROOT"])
MAPS = os.environ["NUPLAN_MAPS_ROOT"]
FILTER = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
sf = yaml.safe_load(open(FILTER))
toks = set(sf["tokens"])
by_map = defaultdict(list)
for log in sf["log_names"]:
    for f in pickle.load(open(DATA / f"navsim_logs/test/{log}.pkl", "rb")):
        if f["token"] in toks:
            m = f["ego2global"]
            by_map[f["map_location"]].append((f["token"], float(m[0, 3]), float(m[1, 3])))
rows = []
for name, items in by_map.items():
    api = get_maps_api(MAPS, "nuplan-maps-v1.0", name)
    for tok, x, y in items:
        p = Point2D(x, y)
        rows.append(dict(token=tok, city=name, in_intersection=bool(api.is_in_layer(p, SemanticMapLayer.INTERSECTION)),
                         near_crosswalk=len(api.get_proximal_map_objects(p, 10.0, [SemanticMapLayer.CROSSWALK])
                                            [SemanticMapLayer.CROSSWALK]) > 0))
    print(name, len(items), flush=True)
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
print(f"wrote {len(df)} -> {a.out}; intersection {df.in_intersection.mean():.1%}, crosswalk {df.near_crosswalk.mean():.1%}")
