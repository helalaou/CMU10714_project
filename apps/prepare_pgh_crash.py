"""Build the Pittsburgh pedestrian-crash panel from data/raw/pgh/ (Task 7).

    python3 apps/download_pgh.py && python3 apps/prepare_pgh_crash.py

Nodes are street intersections in the City of Pittsburgh (OSM drive network,
points within 10 m merged so divided roads count once, dead ends dropped).
Edges are the street segments between them. Periods are quarters 2015Q1-2025Q4.

Outputs (the apps/crash_forecast.py data contract, plus extras for the map):
    data/sidewalk_graph.npz   rows, cols, vals, n
    data/crash_panel.npz      X_static (N,F_s), X_dyn (T,N,F_d), Y (T,N,2) [all, KSI],
                              days, mask, periods, static_names, dynamic_names
    data/pgh_nodes.csv        node, lat, lon, static features
    data/pgh_ped_crashes.csv  one row per snapped pedestrian crash (lat, lon, period, ksi, node)

Static features (OSM snapshot): street_count, road_rank (1 residential .. 5
trunk/motorway), share of incident streets tagged with / without a sidewalk,
metres of mapped sidewalk within 50 m, crossings and traffic signals within 30 m.
Dynamic features (per quarter): log1p weekday bus departures at stops within
100 m (GTFS of the schedule pick in effect mid-quarter), log1p POGOH trips
starting or ending at stations within 300 m, a POGOH-in-service flag, and the
quarter of year as sin/cos. Lagged crash counts are added by crash_forecast.windows.
"""
import glob
import os
import zipfile

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from scipy.spatial import cKDTree

RAW, OUT = "data/raw/pgh", "data"
QUARTERS = pd.period_range("2015Q1", "2025Q4", freq="Q")
CRS = "EPSG:32617"  # UTM 17N, metres
SNAP_M, BUS_M, POGOH_M = 50, 100, 300
ROAD_RANK = {"residential": 1, "unclassified": 1, "living_street": 1, "tertiary": 2,
             "secondary": 3, "primary": 4, "trunk": 5, "motorway": 5}
HAS_SIDEWALK = {"both", "left", "right", "yes", "separate"}


def as_list(v):
    return v if isinstance(v, list) else [v]


def to_xy(lon, lat):
    p = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(CRS)
    return np.c_[p.x, p.y]


def near_count(node_xy, pts_xy, radius, weights=None):
    """Sum of weights (default 1) of points within radius of each node."""
    if len(pts_xy) == 0:
        return np.zeros(len(node_xy))
    w = np.ones(len(pts_xy)) if weights is None else np.asarray(weights, float)
    hits = cKDTree(pts_xy).query_ball_point(node_xy, radius)
    return np.array([w[h].sum() for h in hits])


def build_graph():
    G = ox.project_graph(ox.load_graphml(f"{RAW}/osm/drive.graphml"), to_crs=CRS)
    G = ox.consolidate_intersections(G, tolerance=10, rebuild_graph=True, dead_ends=False)
    G = ox.convert.to_undirected(G)
    nodes = list(G.nodes)
    index = {v: i for i, v in enumerate(nodes)}
    xy = np.array([[G.nodes[v]["x"], G.nodes[v]["y"]] for v in nodes])
    pairs = {(index[u], index[v]) for u, v in G.edges() if u != v}
    pairs |= {(j, i) for i, j in pairs}
    rows, cols = np.array(sorted(pairs)).T

    n = len(nodes)
    rank, yes, no, deg = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for u, v, d in G.edges(data=True):
        tags = {t for k in ("sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right")
                for t in as_list(d.get(k)) if isinstance(t, str)}
        r = max(ROAD_RANK.get(str(h).replace("_link", ""), 1) for h in as_list(d.get("highway")))
        for i in (index[u], index[v]):
            rank[i] = max(rank[i], r)
            deg[i] += 1
            yes[i] += bool(tags & HAS_SIDEWALK)
            no[i] += tags == {"no"}
    street_count = np.array([G.nodes[v].get("street_count", 0) for v in nodes], float)
    static = {"street_count": street_count, "road_rank": rank,
              "sidewalk_tagged_share": yes / np.maximum(deg, 1),
              "no_sidewalk_share": no / np.maximum(deg, 1)}
    return xy, rows, cols, static


def pedestrian_features(xy):
    f = gpd.read_file(f"{RAW}/osm/pedestrian.geojson").to_crs(CRS)
    walks = f[(f.footway == "sidewalk") & (f.geom_type == "LineString")].geometry.values
    steps = [np.arange(0, g.length, 5.0) for g in walks]  # a point every 5 m of sidewalk
    pts = shapely.line_interpolate_point(np.repeat(walks, [len(s) for s in steps]), np.concatenate(steps))
    crossing = f[(f.highway == "crossing") | (f.footway == "crossing")].geometry.centroid
    signals = f[f.highway == "traffic_signals"].geometry.centroid
    return {"sidewalk_m_50m": 5.0 * near_count(xy, shapely.get_coordinates(pts), 50),
            "crossings_30m": near_count(xy, np.c_[crossing.x, crossing.y], 30),
            "signals_30m": near_count(xy, np.c_[signals.x, signals.y], 30)}


def pedestrian_crashes(xy):
    rename = {"DEC_LATITUDE": "DEC_LAT", "DEC_LONGITUDE": "DEC_LONG",
              "PED_SUSP_SERIOUS_INJ_COUNT": "PED_MAJ_INJ_COUNT"}  # 2025 schema
    frames = []
    for path in sorted(glob.glob(f"{RAW}/crashes/*.csv")):
        d = pd.read_csv(path, low_memory=False).rename(columns=rename)
        d = d[(pd.to_numeric(d.MUNICIPALITY, errors="coerce") == 2301) & (d.PED_COUNT > 0)]
        frames.append(d[["CRASH_YEAR", "CRASH_MONTH", "DEC_LAT", "DEC_LONG",
                         "PED_DEATH_COUNT", "PED_MAJ_INJ_COUNT"]].dropna(subset=["DEC_LAT", "DEC_LONG"]))
    c = pd.concat(frames, ignore_index=True)
    c["ksi"] = (c.PED_DEATH_COUNT.fillna(0) + c.PED_MAJ_INJ_COUNT.fillna(0) > 0).astype(int)
    c["period"] = pd.PeriodIndex.from_fields(year=c.CRASH_YEAR, quarter=(c.CRASH_MONTH - 1) // 3 + 1, freq="Q")
    dist, c["node"] = cKDTree(xy).query(to_xy(c.DEC_LONG, c.DEC_LAT))
    print(f"pedestrian crashes: {len(c)}, snapped within {SNAP_M} m: {(dist <= SNAP_M).sum()}")
    print(c.assign(snapped=dist <= SNAP_M).groupby("CRASH_YEAR")[["snapped", "ksi"]].agg(["size", "sum"]))
    return c[dist <= SNAP_M].rename(columns={"DEC_LAT": "lat", "DEC_LONG": "lon"})


def bus_departures(xy):
    """(T, N) weekday departures at stops within BUS_M, from the pick in effect mid-quarter."""
    picks = pd.read_csv(f"{RAW}/prt/picks.csv", dtype={"pickID": str})
    picks = picks[(picks.pickType == "standard") & picks.pickID.map(
        lambda p: os.path.exists(f"{RAW}/prt/gtfs_{p}.zip"))].sort_values("pickStart")
    per_pick = {}
    for pick in picks.pickID:
        z = zipfile.ZipFile(f"{RAW}/prt/gtfs_{pick}.zip")
        cal = pd.read_csv(z.open("calendar.txt"), dtype={"service_id": str})
        trips = pd.read_csv(z.open("trips.txt"), dtype={"service_id": str, "trip_id": str})
        weekday = set(trips.trip_id[trips.service_id.isin(cal.service_id[cal.wednesday == 1])])
        st = pd.read_csv(z.open("stop_times.txt"), usecols=["trip_id", "stop_id"], dtype=str)
        counts = st[st.trip_id.isin(weekday)].stop_id.value_counts().rename("departures")
        stops = pd.read_csv(z.open("stops.txt"), dtype={"stop_id": str}).set_index("stop_id")
        stops = stops.join(counts, how="inner")  # a few stop_times rows cite unknown stops
        per_pick[pick] = near_count(xy, to_xy(stops.stop_lon, stops.stop_lat), BUS_M, stops.departures)
    mid = [str((q.start_time + (q.end_time - q.start_time) / 2).date()) for q in QUARTERS]
    in_effect = [picks.pickID[picks.pickStart <= m].iloc[-1] for m in mid]
    return np.stack([per_pick[p] for p in in_effect])


def pogoh_trips(xy):
    """(T, N) POGOH trips starting or ending at stations within POGOH_M."""
    cache = f"{OUT}/pgh_pogoh_counts.csv"  # reading the XLSX files is slow, so cache
    if not os.path.exists(cache):
        trips = [pd.read_excel(p, usecols=["Start Station Id", "End Station Id", "Start Date"])
                 for p in sorted(glob.glob(f"{RAW}/pogoh/trips_*.xlsx"))]
        t = pd.concat(trips)
        t["period"] = pd.to_datetime(t["Start Date"]).dt.to_period("Q").astype(str)
        ends = pd.concat([t[["period", "Start Station Id"]].set_axis(["period", "station"], axis=1),
                          t[["period", "End Station Id"]].set_axis(["period", "station"], axis=1)])
        ends.groupby(["period", "station"]).size().rename("trips").reset_index().to_csv(cache, index=False)
    counts = pd.read_csv(cache)
    st = pd.concat([pd.read_excel(p) for p in sorted(glob.glob(f"{RAW}/pogoh/stations_*.xlsx"))])
    st = st.drop_duplicates("Id", keep="last").set_index("Id")  # latest location of each station
    out = np.zeros((len(QUARTERS), len(xy)))
    for t, q in enumerate(QUARTERS):
        c = counts[(counts.period == str(q)) & counts.station.isin(st.index)]
        loc = st.loc[c.station]
        out[t] = near_count(xy, to_xy(loc.Longitude, loc.Latitude), POGOH_M, c.trips.values)
    return out


def main():
    xy, rows, cols, static = build_graph()
    static |= pedestrian_features(xy)
    n, T = len(xy), len(QUARTERS)
    print(f"intersections: {n}, street segments: {len(rows) // 2}")

    crashes = pedestrian_crashes(xy)
    Y = np.zeros((T, n, 2), dtype=np.int64)
    t_index = {q: t for t, q in enumerate(QUARTERS)}
    for t, node, ksi in zip(crashes.period.map(t_index), crashes.node, crashes.ksi):
        Y[t, node, 0] += 1
        Y[t, node, 1] += ksi

    q = np.array([p.quarter for p in QUARTERS])
    dynamic = {"log_bus_departures": np.log1p(bus_departures(xy)),
               "log_pogoh_trips": np.log1p(pogoh_trips(xy)),
               "pogoh_in_service": np.repeat((QUARTERS >= pd.Period("2022Q2")).astype(float)[:, None], n, 1),
               "quarter_sin": np.repeat(np.sin(2 * np.pi * q / 4)[:, None], n, 1),
               "quarter_cos": np.repeat(np.cos(2 * np.pi * q / 4)[:, None], n, 1)}

    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/sidewalk_graph.npz", rows=rows, cols=cols, vals=np.ones(len(rows), np.float32), n=n)
    np.savez(f"{OUT}/crash_panel.npz",
             X_static=np.stack(list(static.values()), 1).astype(np.float32),
             X_dyn=np.stack(list(dynamic.values()), -1).astype(np.float32),
             Y=Y, days=np.array([(p.end_time - p.start_time).days + 1 for p in QUARTERS]),
             mask=np.ones((T, n), np.int64), periods=np.array([str(p) for p in QUARTERS]),
             static_names=list(static), dynamic_names=list(dynamic))
    lonlat = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=CRS).to_crs("EPSG:4326")
    pd.DataFrame({"node": range(n), "lat": lonlat.y, "lon": lonlat.x, **static}).to_csv(
        f"{OUT}/pgh_nodes.csv", index=False)
    crashes.assign(period=crashes.period.astype(str))[["lat", "lon", "period", "ksi", "node"]].to_csv(
        f"{OUT}/pgh_ped_crashes.csv", index=False)
    print(f"wrote {OUT}/sidewalk_graph.npz, crash_panel.npz (T={T}, N={n}, "
          f"F_s={len(static)}, F_d={len(dynamic)}), pgh_nodes.csv, pgh_ped_crashes.csv")


if __name__ == "__main__":
    main()
