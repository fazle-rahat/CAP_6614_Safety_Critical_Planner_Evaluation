"""Waymo map -> the three map products NAVSIM's PDM scorer reads from a metric cache:

  * drivable_area_map (PDMDrivableMap): road surface (ROADBLOCK, token "road_<k>": lane corridors widened by
    ROAD_GROW and cut at the road edges / kerbs, i.e. kerb to kerb like nuPlan's roadblocks), lane polygons
    (LANE / LANE_CONNECTOR, token = lane id), intersection polygons (INTERSECTION, from interpolating lanes)
    and driveways (CARPARK_AREA). DAC uses ROADBLOCK / INTERSECTION / CARPARK_AREA;
  * centerline (list of StateSE2 for PDMPath): the lane-graph path the logged human drove, extended forward;
  * route_lane_ids: lanes on that path plus their same-direction neighbours (stand-in for nuPlan route roadblocks).

Waymo gives lane centre lines, not lane polygons. Lane polygons are the centre line buffered by a half-width
estimated from the lane's referenced boundary lines (road_line / road_edge), else half the distance to a
neighbouring lane, else 1.85 m (half of a 3.7 m lane), clipped to [1.4, 2.5] m. Version 1 used lane polygons + 0.3 m
as the road; the logged human then failed DAC in 7.8% of scenes (inside turns, between lanes, lane-to-kerb gaps),
so version 2 (this) uses the kerb-bounded road surface. Bike lanes are excluded.
All geometry is in the Waymo global (map) frame, the same frame as the converted logs' ego2global.
"""
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

HW_DEFAULT, HW_MIN, HW_MAX = 1.85, 1.4, 2.5
ROAD_PAD = 0.3
ROAD_GROW = 3.0  # how far beyond a lane's own width the road surface may reach before a kerb cuts it
BIKE_LANE = 3
MPH = 0.44704
DEFAULT_SPEED = 25 * MPH  # used when a lane has no speed limit (9% of lanes)


@dataclass
class Lane:
    id: str
    xy: np.ndarray
    heading: np.ndarray
    hw: float
    interpolating: bool
    speed_limit_mps: float
    exits: List[str]
    entries: List[str]
    neighbors: List[str]
    polygon: Optional[Polygon] = None
    line: Optional[LineString] = None
    roadblock_id: str = ""

    def get_roadblock_id(self):
        return self.roadblock_id


def _headings(xy):
    d = np.diff(xy, axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    return np.concatenate([h, h[-1:]]) if len(h) else np.zeros(len(xy))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class WaymoMap:
    def __init__(self, map_pkl: str):
        m = pickle.load(open(map_pkl, "rb"))
        feats = m["features"]
        by_id = {f["id"]: f for f in feats}
        lines = {f["id"]: LineString(f["polyline"][:, :2]) for f in feats
                 if f["type"] in ("road_line", "road_edge") and len(f["polyline"]) >= 2}
        self.lanes: Dict[str, Lane] = {}
        raw = [f for f in feats if f["type"] == "lane" and f["lane_type"] != BIKE_LANE and len(f["polyline"]) >= 2]
        lane_ids = {f["id"] for f in raw}
        for f in raw:
            xy = f["polyline"][:, :2].astype(np.float64)
            keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.05])
            xy = xy[keep]
            if len(xy) < 2:
                continue
            ln = LineString(xy)
            # half-width from referenced boundaries
            ds = []
            for (s, e, bid, _) in f["left_boundaries"] + f["right_boundaries"]:
                if bid in lines:
                    pts = shapely.points(f["polyline"][s:e + 1, :2])
                    ds.append(np.median(shapely.distance(pts, lines[bid])))
            nb = [i for i in f["left_neighbors"] + f["right_neighbors"] if i in lane_ids]
            if ds:
                hw = float(np.median(ds))
            elif nb:
                nd = [ln.distance(LineString(by_id[i]["polyline"][:, :2])) for i in nb if len(by_id[i]["polyline"]) >= 2]
                hw = float(np.median(nd)) / 2 if nd else HW_DEFAULT
                hw = hw if hw > 0.5 else HW_DEFAULT
            else:
                hw = HW_DEFAULT
            hw = float(np.clip(hw, HW_MIN, HW_MAX))
            sid = str(f["id"])
            self.lanes[sid] = Lane(
                id=sid, xy=xy, heading=_headings(xy), hw=hw, interpolating=bool(f["interpolating"]),
                speed_limit_mps=(f["speed_limit_mph"] * MPH) if f["speed_limit_mph"] > 0 else DEFAULT_SPEED,
                exits=[str(i) for i in f["exit_lanes"] if i in lane_ids],
                entries=[str(i) for i in f["entry_lanes"] if i in lane_ids],
                neighbors=[str(i) for i in nb],
                polygon=ln.buffer(hw, cap_style="flat"), line=ln, roadblock_id=f"rb_{sid}",
            )
        self.driveways = [Polygon(f["polygon"][:, :2]).buffer(0) for f in feats
                          if f["type"] == "driveway" and len(f["polygon"]) >= 3]
        self.crosswalks = [Polygon(f["polygon"][:, :2]).buffer(0) for f in feats
                           if f["type"] == "crosswalk" and len(f["polygon"]) >= 3]
        self._ids = list(self.lanes)
        self._tree = shapely.STRtree([self.lanes[i].polygon for i in self._ids])
        self._edges = [lines[f["id"]] for f in feats if f["type"] == "road_edge" and f["id"] in lines]
        self._road = None

    def road_surface(self):
        """Drivable road surface: lane corridors widened by ROAD_GROW, cut by the road edges (kerbs), keeping the
        pieces that contain lane area. Matches nuPlan's roadblock / intersection polygons, which span kerb to kerb
        (lane buffers alone leave gaps between lanes, between lanes and kerbs, and inside turns)."""
        if self._road is None:
            grown = unary_union([l.line.buffer(l.hw + ROAD_GROW, cap_style="round") for l in self.lanes.values()])
            core = unary_union([l.polygon for l in self.lanes.values()])
            cut = grown.difference(unary_union([e.buffer(0.05) for e in self._edges])) if self._edges else grown
            pieces = [p for p in getattr(cut, "geoms", [cut]) if p.intersection(core).area > 1.0]
            self._road = pieces
        return self._road

    # ------------------------------------------------------------------ queries
    def lanes_at(self, x, y, heading=None, max_dh=np.radians(45)):
        """Lanes whose polygon contains (x, y), sorted by lateral distance; optional heading agreement."""
        p = Point(x, y)
        out = []
        for k in self._tree.query(p, predicate="intersects"):
            lane = self.lanes[self._ids[k]]
            s = lane.line.project(p)
            d = lane.line.distance(p)
            if heading is not None:
                j = min(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane.xy, axis=0), axis=1))], s), len(lane.xy) - 1)
                if abs(wrap(lane.heading[j] - heading)) > max_dh:
                    continue
            out.append((d, lane.id))
        return [i for _, i in sorted(out)]

    def nearest_lane(self, x, y, heading, radius=10.0, max_dh=np.radians(45)):
        p = Point(x, y)
        best = None
        for k in self._tree.query(p.buffer(radius)):
            lane = self.lanes[self._ids[k]]
            s = lane.line.project(p)
            cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane.xy, axis=0), axis=1))]
            j = min(np.searchsorted(cum, s), len(lane.xy) - 1)
            if abs(wrap(lane.heading[j] - heading)) > max_dh:
                continue
            d = lane.line.distance(p)
            if best is None or d < best[0]:
                best = (d, lane.id)
        return best[1] if best else None

    # ------------------------------------------------------------------ route
    def route_from_path(self, xy, yaw, extend_m=150.0):
        """Lane sequence followed by a logged path (N,2)/(N,) in global coords, extended forward along exits.
        Returns (lane id sequence, list of (x, y, heading) centre-line points)."""
        seq = []
        for (x, y), h in zip(xy, yaw):
            c = self.lanes_at(x, y, h)
            lid = None
            if seq and seq[-1] in c:
                lid = seq[-1]  # stay on the current lane while still inside it
            elif c:
                lid = c[0]
            else:
                lid = self.nearest_lane(x, y, h, radius=4.0)
            if lid is not None and (not seq or seq[-1] != lid):
                if lid in seq:  # oscillation between overlapping lanes: cut back
                    seq = seq[: seq.index(lid) + 1]
                else:
                    seq.append(lid)
        if not seq:
            lid = self.nearest_lane(xy[0, 0], xy[0, 1], yaw[0], radius=15.0)
            if lid is None:
                return [], []
            seq = [lid]
        # extend forward: straightest exit
        total = 0.0
        last = self.lanes[seq[-1]]
        while total < extend_m and last.exits:
            h_end = last.heading[-1]
            nxt = min(last.exits, key=lambda i: abs(wrap(self.lanes[i].heading[0] - h_end)))
            if nxt in seq:
                break
            seq.append(nxt)
            last = self.lanes[nxt]
            total += last.line.length
        # stitch centre line; at lane changes (not exit-connected) cut both lanes at the switch point
        pts = []
        for k, lid in enumerate(seq):
            lane = self.lanes[lid]
            P = lane.xy
            H = lane.heading
            if k > 0 and lid not in self.lanes[seq[k - 1]].exits and pts:
                s = lane.line.project(Point(pts[-1][0], pts[-1][1]))
                cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
                j = int(np.searchsorted(cum, s))
                P, H = P[j:], H[j:]
            if k + 1 < len(seq) and seq[k + 1] not in lane.exits:
                nl = self.lanes[seq[k + 1]]
                # cut this lane where the next (neighbour) lane is closest to the logged switch point
                switch = None
                for (x, y), h in zip(xy, yaw):
                    if seq[k + 1] in self.lanes_at(x, y, h):
                        switch = Point(x, y)
                        break
                if switch is not None:
                    s = lane.line.project(switch)
                    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane.xy, axis=0), axis=1))]
                    j0 = len(lane.xy) - len(P)
                    j = max(int(np.searchsorted(cum, s)) - j0, 1)
                    P, H = P[:j], H[:j]
            for p, h in zip(P, H):
                if pts and np.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < 0.2:
                    continue
                pts.append((float(p[0]), float(p[1]), float(h)))
        # recompute headings from the stitched polyline (lane-change joints)
        arr = np.array(pts)
        if len(arr) >= 2:
            arr[:, 2] = _headings(arr[:, :2])
        return seq, [tuple(p) for p in arr]

    def route_lane_ids(self, seq):
        ids = list(dict.fromkeys(seq))
        for lid in seq:
            for n in self.lanes[lid].neighbors:
                if n not in ids:
                    ids.append(n)
        return ids

    # ------------------------------------------------------------------ drivable map
    def drivable_geometries(self, x, y, radius=100.0):
        """(tokens, types, geometries) around (x, y), with nuPlan SemanticMapLayer types."""
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L

        area = Point(x, y).buffer(radius)
        toks, types, geoms = [], [], []
        # drivable road surface (kerb to kerb), the layer DAC checks
        for j, g in enumerate(self.road_surface()):
            if g.intersects(area):
                toks.append(f"road_{j}")
                types.append(L.ROADBLOCK)
                geoms.append(g)
        idx = self._tree.query(area)
        inter = []
        for k in idx:
            lane = self.lanes[self._ids[k]]
            toks.append(lane.id)
            types.append(L.LANE_CONNECTOR if lane.interpolating else L.LANE)
            geoms.append(lane.polygon)
            if lane.interpolating:
                inter.append(lane.polygon.buffer(ROAD_PAD))
        if inter:
            u = unary_union(inter)
            for j, g in enumerate(getattr(u, "geoms", [u])):
                toks.append(f"isec_{j}")
                types.append(L.INTERSECTION)
                geoms.append(g)
        for j, g in enumerate(self.driveways):
            if g.intersects(area):
                toks.append(f"drive_{j}")
                types.append(L.CARPARK_AREA)
                geoms.append(g)
        return toks, types, geoms
