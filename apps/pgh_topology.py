"""Do slope, approach geometry or network position predict where pedestrian crashes occur?

    python3 apps/pgh_topology.py     # -> data/pgh_topology.csv, results/pgh_topology_tests.{json,png}

Elevation: USGS 3DEP bare-earth DEM, 5 m, fetched as 2x2 tiles for the city's bounding box.
Per intersection, on the same graph as prepare_pgh_crash.build_graph:
  slope     max_approach_grade    steepest street within 30 m of the node (|rise|/run, %)
            downhill_approach     steepest leg on which traffic descends into the node (%)
            terrain_slope         DEM slope at the node (%)
            bridges and tunnels are skipped (the DEM is the ground, not the deck)
  angles    min_leg_angle         smallest angle between two street legs (deg); acute = skewed
            crossing_skew         for mapped OSM crosswalks, 90 - angle between the crosswalk
                                  and the street it crosses (deg); 0 = perpendicular
            crossing_length_m     length of those crosswalks
  network   log_betweenness       share of shortest paths (by length) through the node
            closeness             inverse mean shortest-path distance (by length)
            mean_leg_length_m     mean street-segment length (block size)
Tests, node level (training-quarter totals, log-days offset, robust SEs):
  association of each feature alone and adjusted for the 7 OSM features and bus
  departures; prediction of test-quarter totals with and without the new features;
  Moran's I of model residuals on the street graph, and whether neighbours'
  training crashes add to a node's own (the question a graph model asks).
"""
import json
import os
import sys
import urllib.parse
import urllib.request

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import scipy.sparse as sp
import shapely
import statsmodels.api as sm
import tifffile
from scipy import ndimage, stats
from shapely.geometry import LineString, Point

sys.path.append(os.path.dirname(__file__))
import crash_forecast as cf  # noqa: E402
from prepare_pgh_crash import CRS, RAW, as_list  # noqa: E402

DEM_RES, LEG_M = 5.0, 30.0
DEM_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?"
NEW = ["max_approach_grade", "downhill_approach", "terrain_slope", "min_leg_angle", "crossing_skew",
       "crossing_length_m", "log_betweenness", "closeness", "mean_leg_length_m"]


def dem():
    """(elevation array, xmin, ymax) in EPSG:32617, cached as npz."""
    path = f"{RAW}/dem/pgh_dem_5m.npz"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        b = gpd.read_file(f"{RAW}/osm/city.geojson").to_crs(CRS).total_bounds
        x0, y0, x1, y1 = np.floor(b[0] / 10) * 10 - 200, np.floor(b[1] / 10) * 10 - 200, \
            np.ceil(b[2] / 10) * 10 + 200, np.ceil(b[3] / 10) * 10 + 200
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        rows = []
        for ya, yb in ((ym, y1), (y0, ym)):                    # top row first
            row = []
            for xa, xb in ((x0, xm), (xm, x1)):
                q = urllib.parse.urlencode({
                    "bbox": f"{xa},{ya},{xb},{yb}", "bboxSR": 32617, "imageSR": 32617,
                    "size": f"{round((xb - xa) / DEM_RES)},{round((yb - ya) / DEM_RES)}", "format": "tiff",
                    "pixelType": "F32", "interpolation": "RSP_BilinearInterpolation", "f": "image"})
                tmp = f"{RAW}/dem/tile.tif"
                urllib.request.urlretrieve(DEM_URL + q, tmp)
                row.append(tifffile.imread(tmp)); os.remove(tmp)
            rows.append(np.hstack(row))
        np.savez_compressed(path, z=np.vstack(rows), xmin=x0, ymax=y1)
    d = np.load(path)
    return d["z"], float(d["xmin"]), float(d["ymax"])


def sampler(z, xmin, ymax):
    def at(xy):
        xy = np.atleast_2d(xy)
        return ndimage.map_coordinates(z, [(ymax - xy[:, 1]) / DEM_RES - 0.5, (xy[:, 0] - xmin) / DEM_RES - 0.5],
                                       order=1, mode="nearest")
    return at


def flagged(d, key):
    return any(str(v).lower() not in ("nan", "no", "none", "false") for v in as_list(d.get(key)))


def legs(G, xy, index):
    """Per node: list of (leg LineString oriented away from the node, is_bridge_or_tunnel)."""
    out = [[] for _ in range(len(xy))]
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        geom = d.get("geometry") or LineString([xy[index[u]], xy[index[v]]])
        skip = flagged(d, "bridge") or flagged(d, "tunnel")
        for a in (u, v):
            p = Point(xy[index[a]])
            g = geom if Point(geom.coords[0]).distance(p) <= Point(geom.coords[-1]).distance(p) else geom.reverse()
            out[index[a]].append((g, skip))
    return out


def acute(b1, b2):
    """Acute angle between two undirected lines with bearings b1, b2 (deg)."""
    return np.abs((b1 - b2 + 90) % 180 - 90)


def bearing(p, q):
    return np.degrees(np.arctan2(q[0] - p[0], q[1] - p[1])) % 360


def topology_features():
    G = ox.project_graph(ox.load_graphml(f"{RAW}/osm/drive.graphml"), to_crs=CRS)
    G = ox.consolidate_intersections(G, tolerance=10, rebuild_graph=True, dead_ends=False)
    G = ox.convert.to_undirected(G)
    nodes = list(G.nodes)
    index = {v: i for i, v in enumerate(nodes)}
    xy = np.array([[G.nodes[v]["x"], G.nodes[v]["y"]] for v in nodes])
    ref = pd.read_csv("data/pgh_nodes.csv")
    chk = gpd.GeoSeries(gpd.points_from_xy(ref.lon, ref.lat), crs=4326).to_crs(CRS)
    assert len(ref) == len(xy) and np.abs(np.c_[chk.x, chk.y] - xy).max() < 0.01, "graph differs from panel"

    z = sampler(*dem())
    z_node, n = z(xy), len(xy)
    f = {k: np.full(n, np.nan) for k in NEW}
    gy, gx = np.gradient(dem()[0], DEM_RES)
    f["terrain_slope"] = 100 * sampler(np.hypot(gx, gy), *dem()[1:])(xy)
    L = legs(G, xy, index)
    leg_lines = []
    for i, ls in enumerate(L):
        grades, bears, lens = [], [], []
        for g, skip in ls:
            lens.append(g.length)
            d = min(LEG_M, g.length)
            p = np.array(g.interpolate(min(20.0, g.length / 2)).coords[0])
            bears.append(bearing(xy[i], p))
            if not skip and d >= 5:
                grades.append(100 * (z(np.array(g.interpolate(d).coords[0]))[0] - z_node[i]) / d)
            leg_lines.append((i, shapely.ops.substring(g, 0, d) if d > 0 else g, bears[-1]))
        if grades:
            f["max_approach_grade"][i] = np.max(np.abs(grades))
            f["downhill_approach"][i] = max(0.0, np.max(grades))  # leg rises away = traffic descends in
        if len(bears) >= 2:
            s = np.sort(bears)
            f["min_leg_angle"][i] = np.min(np.diff(np.r_[s, s[0] + 360]))
        f["mean_leg_length_m"][i] = np.mean(lens) if lens else np.nan

    # crosswalk geometry: each OSM crossing way -> nearest leg within 30 m
    ped = gpd.read_file(f"{RAW}/osm/pedestrian.geojson").to_crs(CRS)
    cw = ped[(ped.footway == "crossing") & (ped.geom_type == "LineString")].geometry
    legs_gs = gpd.GeoDataFrame({"node": [l[0] for l in leg_lines], "bear": [l[2] for l in leg_lines]},
                               geometry=[l[1] for l in leg_lines], crs=CRS)
    cw_gdf = gpd.GeoDataFrame({"length": cw.length.values,
                               "bear": [bearing(g.coords[0], g.coords[-1]) for g in cw]},
                              geometry=cw.centroid.values, crs=CRS)
    j = gpd.sjoin_nearest(cw_gdf, legs_gs, max_distance=30, how="inner")
    j = j[~j.index.duplicated()]
    j["skew"] = 90 - acute(j.bear_left, j.bear_right)
    agg = j.groupby("node")[["skew", "length"]].mean()
    f["crossing_skew"][agg.index] = agg["skew"].values
    f["crossing_length_m"][agg.index] = agg["length"].values

    H = nx.Graph()
    H.add_nodes_from(range(n))
    for u, v, d in G.edges(data=True):
        if u != v:
            a, b, w = index[u], index[v], d["length"]
            if not H.has_edge(a, b) or H[a][b]["length"] > w:
                H.add_edge(a, b, length=w)
    btw = nx.betweenness_centrality(H, k=2000, weight="length", seed=0)
    clo = nx.closeness_centrality(H, distance="length")
    f["log_betweenness"] = np.log10(1e-5 + np.array([btw[i] for i in range(n)]))
    f["closeness"] = 1000 * np.array([clo[i] for i in range(n)])  # per km
    out = pd.DataFrame({"node": range(n), "elevation_m": z_node, **f})
    out.to_csv("data/pgh_topology.csv", index=False)
    print(f"crosswalks matched to a leg: {len(j)}; nodes with one: {len(agg)}")
    return out


def fit(X, y, off):
    return sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Poisson(),
                  offset=off).fit(cov_type="HC0")


def rr(res, j):
    b, se = res.params[j], res.bse[j]
    return {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)), "hi": float(np.exp(b + 1.96 * se)),
            "p": float(2 * stats.norm.sf(abs(b / se)))}


def morans_i(r, W, perms=999, seed=0):
    r = r - r.mean()
    I = lambda v: float(v @ (W @ v) / (v @ v))
    rng = np.random.default_rng(seed)
    null = np.array([I(rng.permutation(r)) for _ in range(perms)])
    obs = I(r)
    return {"I": obs, "p": float((1 + (null >= obs).sum()) / (perms + 1))}


def main():
    topo = pd.read_csv("data/pgh_topology.csv") if os.path.exists("data/pgh_topology.csv") else topology_features()
    p, g = np.load("data/crash_panel.npz"), np.load("data/sidewalk_graph.npz")
    Y, days = p["Y"][..., 0].astype(float), p["days"].astype(float)
    T, N = Y.shape
    train_t, _, test_t = cf.temporal_split(T, 4)
    y_tr, y_te = Y[train_t].sum(0), Y[test_t].sum(0)
    off_tr, off_te = np.full(N, np.log(days[train_t].sum())), np.full(N, np.log(days[test_t].sum()))
    dyn = list(p["dynamic_names"])
    controls = pd.DataFrame(p["X_static"], columns=p["static_names"]).assign(
        log_bus_departures=p["X_dyn"][train_t, :, dyn.index("log_bus_departures")].mean(0))
    W = sp.csr_matrix((np.ones(len(g["rows"])), (g["rows"], g["cols"])), shape=(N, N))
    W = sp.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W   # row-standardised
    hist = np.log1p(y_tr)
    nbr_hist = np.log1p(W @ y_tr)

    def z(df):
        df = df.astype(float)
        df = df.fillna(df.mean())          # crosswalk features exist only where crosswalks are mapped
        return ((df - df.mean()) / df.std()).values

    # association
    assoc = {}
    for k in NEW:
        has = topo[k].notna().values
        uni = fit(z(topo[[k]])[has], y_tr[has], off_tr[has])
        adj = fit(z(pd.concat([topo[[k]], controls], axis=1))[has], y_tr[has], off_tr[has])
        rho, rp = stats.spearmanr(topo[k][has], y_tr[has] / days[train_t].sum())
        assoc[k] = {"n": int(has.sum()), "univariate": rr(uni, 1), "adjusted": rr(adj, 1),
                    "spearman": {"rho": float(rho), "p": float(rp)}}
    joint = fit(z(pd.concat([topo[NEW], controls], axis=1)), y_tr, off_tr)
    for j, k in enumerate(NEW):
        assoc[k]["joint"] = rr(joint, j + 1)

    # prediction of test totals (static features: no leakage)
    def score(mu):
        out = {"deviance": cf.poisson_deviance(y_te, mu)}
        for k in (50, 100):
            out |= cf.hotspot_metrics(y_te, mu, k)
        return out

    sets = {"controls": controls, "controls + topology": pd.concat([controls, topo[NEW]], axis=1)}
    pred, resid = {"constant rate": score(np.full(N, y_tr.sum() / N * days[test_t].sum() / days[train_t].sum()))}, {}
    for name, df in sets.items():
        for extra, cols in (("", []), (" + own history", ["hist"]), (" + own + neighbour history", ["hist", "nbr"])):
            X = pd.concat([df.reset_index(drop=True), pd.DataFrame({"hist": hist, "nbr": nbr_hist})[cols]], axis=1)
            res = fit(z(X), y_tr, off_tr)
            mu = res.predict(sm.add_constant(z(X), has_constant="add"), offset=off_te)
            pred[name + extra] = score(mu)
            if not extra:
                resid[name] = (y_tr - res.fittedvalues) / np.sqrt(res.fittedvalues)
            if cols == ["hist", "nbr"]:
                pred[name + extra]["neighbour_history_rr"] = rr(res, X.shape[1])
    null = pred["constant rate"]["deviance"]
    for v in pred.values():
        v["deviance_explained"] = 1 - v["deviance"] / null
    pred["historical average"] = score(y_tr / days[train_t].sum() * days[test_t].sum())
    moran = {"raw crash rate": morans_i(y_tr, W)} | {f"residual, {k}": morans_i(v, W) for k, v in resid.items()}

    os.makedirs("results", exist_ok=True)
    json.dump({"association": assoc, "prediction": pred, "morans_i": moran,
               "summary": topo[NEW + ["elevation_m"]].describe().round(3).to_dict()},
              open("results/pgh_topology_tests.json", "w"), indent=2)

    labels = {"max_approach_grade": "Steepest approach grade", "downhill_approach": "Downhill approach grade",
              "terrain_slope": "Terrain slope at node", "min_leg_angle": "Smallest angle between legs",
              "crossing_skew": "Crosswalk skew from 90°", "crossing_length_m": "Crosswalk length",
              "log_betweenness": "Betweenness (log)", "closeness": "Closeness",
              "mean_leg_length_m": "Mean block length"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for off, kind, c, mk in ((-0.17, "univariate", "#898781", "o"), (0.17, "adjusted", "#2a78d6", "s")):
        for i, k in enumerate(NEW):
            v = assoc[k][kind]
            ax.plot([v["lo"], v["hi"]], [i + off] * 2, color=c, lw=2.5, solid_capstyle="round")
            ax.plot(v["rr"], i + off, mk, color=c, ms=7, label=kind if i == 0 else None)
    ax.axvline(1, color="#0b0b0b", lw=1, alpha=0.4)
    ax.set_yticks(range(len(NEW)), [labels[k] for k in NEW]); ax.invert_yaxis(); ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4], ["0.3", "0.5", "0.75", "1", "1.5", "2", "3", "4"]); ax.minorticks_off()
    ax.set_xlabel("crash rate ratio per SD (95% CI); adjusted = + 7 OSM features and bus departures")
    ax.grid(axis="x", color="#0b0b0b", alpha=0.08); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    fig.suptitle("Slope, approach geometry and network position", x=0.02, ha="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
    fig.savefig("results/pgh_topology_tests.png", dpi=200)
    print(json.dumps({"prediction": pred, "morans_i": moran}, indent=1))


if __name__ == "__main__":
    main()
