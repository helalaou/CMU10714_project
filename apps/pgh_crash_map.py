"""Interactive map of test-period crash forecasts on the Pittsburgh street graph.

    python3 apps/pgh_crash_map.py                  # -> results/pgh_crash_map.html

Layers (toggle in the top-right control):
  * OSM sidewalks and the city boundary (context)
  * expected pedestrian crashes per intersection over the test quarters,
    from results/pgh_crash_<run>.npz (blue: darker and larger = more)
  * top-k hotspots of the model (solid ring) and of the historical average (dashed ring)
  * actual pedestrian crashes in the test quarters (orange; KSI larger with a dark ring)
"""
import argparse
import json
import os
import sys

import folium
import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from crash_forecast import temporal_split  # noqa: E402

RAW = "data/raw/pgh"
BLUES = ["#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]  # sequential, light -> dark
ORANGE, INK, MUTED = "#eb6834", "#0b0b0b", "#898781"
BIN_PCT = [50, 80, 95, 99]  # percentile edges of predicted counts


def legend(edges, k):
    rows = "".join(
        f'<div><span style="display:inline-block;width:{6 + 2 * i}px;height:{6 + 2 * i}px;'
        f'border-radius:50%;background:{c};margin-right:6px"></span>{lo:.3f}-{hi:.3f}</div>'
        for i, (c, lo, hi) in enumerate(zip(BLUES, edges[:-1], edges[1:])))
    return folium.Element(f"""
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:#fcfcfb;color:#0b0b0b;
         padding:10px 12px;border:1px solid rgba(11,11,11,.1);border-radius:6px;font:12px system-ui">
      <b>Expected pedestrian crashes, test quarters</b>{rows}
      <div style="margin-top:6px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;
        border:2px solid {INK};margin-right:6px"></span>model top-{k}
        &nbsp;<span style="display:inline-block;width:10px;height:10px;border-radius:50%;
        border:2px dashed {MUTED};margin-right:6px"></span>historical-average top-{k}</div>
      <div><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{ORANGE};
        margin-right:6px"></span>actual crash &nbsp;<span style="display:inline-block;width:10px;height:10px;
        border-radius:50%;background:{ORANGE};border:2px solid {INK};margin-right:6px"></span>KSI crash</div>
    </div>""")


def main(args):
    nodes = pd.read_csv("data/pgh_nodes.csv")
    panel = np.load("data/crash_panel.npz")
    run = np.load(f"results/pgh_crash_{args.run}.npz")
    result = json.load(open(f"results/pgh_crash_{args.run}.json"))
    test_t, periods = run["test_t"], panel["periods"]
    nodes["predicted"] = run["mu_test"][..., 0].sum(0)
    nodes["predicted_ksi"] = run["mu_test"][..., 1].sum(0)
    nodes["actual"] = panel["Y"][test_t, :, 0].sum(0)
    Y, days = panel["Y"], panel["days"]
    train_t, _, _ = temporal_split(len(periods), result["config"]["lookback"])
    nodes["historical_avg"] = (Y[train_t, :, 0].sum(0) / days[train_t].sum()) * days[test_t].sum()

    m = folium.Map(location=[nodes.lat.mean(), nodes.lon.mean()], zoom_start=13, tiles="Esri.WorldGrayCanvas")
    folium.GeoJson(gpd.read_file(f"{RAW}/osm/city.geojson"), name="City boundary",
                   style_function=lambda _: {"color": MUTED, "weight": 2, "dashArray": "6 4", "fill": False}).add_to(m)
    ped = gpd.read_file(f"{RAW}/osm/pedestrian.geojson")
    walks = ped[(ped.footway == "sidewalk") & (ped.geom_type == "LineString")][["geometry"]]
    walks["geometry"] = walks.to_crs(32617).simplify(1.0).to_crs(4326)
    folium.GeoJson(walks, name="OSM sidewalks", show=True,
                   style_function=lambda _: {"color": MUTED, "weight": 1, "opacity": 0.6}).add_to(m)

    edges = np.r_[0, np.percentile(nodes.predicted, BIN_PCT), nodes.predicted.max()]
    risk = folium.FeatureGroup(name=f"Expected crashes ({args.run} model)").add_to(m)
    for r in nodes.itertuples():
        b = min(np.searchsorted(edges, r.predicted, side="right") - 1, len(BLUES) - 1)
        folium.CircleMarker(
            [r.lat, r.lon], radius=1.5 + 1.5 * b, color="#fcfcfb", weight=0.5 if b else 0, fill=True,
            fill_color=BLUES[b], fill_opacity=0.9 if b else 0.5,
            tooltip=(f"intersection {r.node}<br>expected crashes: {r.predicted:.3f} "
                     f"(KSI {r.predicted_ksi:.3f})<br>historical average: {r.historical_avg:.3f}"
                     f"<br>actual: {r.actual}<br>crossings within 30 m: {r.crossings_30m:.0f}, "
                     f"signals: {r.signals_30m:.0f}, sidewalk m within 50 m: {r.sidewalk_m_50m:.0f}"),
        ).add_to(risk)

    for name, col, style in (("model", "predicted", {"color": INK}),
                             ("historical average", "historical_avg", {"color": MUTED, "dash_array": "4 3"})):
        group = folium.FeatureGroup(name=f"Top-{args.k} hotspots: {name}").add_to(m)
        for r in nodes.nlargest(args.k, col).itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=11, weight=2, fill=False, **style,
                                tooltip=f"{name} top-{args.k}: intersection {r.node}").add_to(group)

    crashes = pd.read_csv("data/pgh_ped_crashes.csv")
    crashes = crashes[crashes.period.isin(periods[test_t])]
    group = folium.FeatureGroup(name=f"Actual crashes {periods[test_t[0]]}-{periods[test_t[-1]]}").add_to(m)
    for r in crashes.itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=6 if r.ksi else 4, weight=2 if r.ksi else 1,
                            color=INK if r.ksi else "#fcfcfb", fill=True, fill_color=ORANGE, fill_opacity=0.95,
                            tooltip=f"{r.period} pedestrian crash{' (KSI)' if r.ksi else ''}").add_to(group)

    m.get_root().html.add_child(legend(edges, args.k))
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="sparse", help="results/pgh_crash_<run>.npz")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--out", default="results/pgh_crash_map.html")
    main(p.parse_args())
