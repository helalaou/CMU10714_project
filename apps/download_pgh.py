"""Download the raw Pittsburgh data for the crash application.

    python3 apps/download_pgh.py                    # everything (~400 MB)
    python3 apps/download_pgh.py --only gtfs osm    # a subset

Everything lands in data/raw/pgh/ (git-ignored); files already there are
skipped. File lists come from the WPRDC (CKAN) API, so nothing is hard-coded.

    crashes/<year>.csv         Allegheny County crash records (PennDOT), 2015-2025
    pogoh/trips_<yyyy-mm>.xlsx POGOH bike-share trips (service began May 2022)
    pogoh/stations_*.xlsx      POGOH station snapshots (id, lat, lon, docks)
    prt/picks.csv              PRT schedule periods ("picks"), start/end dates
    prt/gtfs_<pick>.zip        one HastusClever GTFS feed per pick in effect
    osm/city.geojson           City of Pittsburgh boundary
    osm/drive.graphml          OSM drivable street network (intersections = nodes)
    osm/pedestrian.geojson     OSM sidewalks, crossings, traffic signals
"""
import argparse
import json
import os
import re
import urllib.request
from datetime import datetime

import pandas as pd

RAW = "data/raw/pgh"
YEARS = range(2015, 2026)
CKAN = "https://data.wprdc.org/api/3/action/package_show?id="


def resources(package):
    with urllib.request.urlopen(CKAN + package) as response:
        return json.load(response)["result"]["resources"]


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print("downloading", path, flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)


def crashes():
    for r in resources("allegheny-county-crash-data"):
        m = re.fullmatch(r"(\d{4}) Crash Data", r["name"].strip())
        if m and int(m[1]) in YEARS:
            fetch(r["url"], f"{RAW}/crashes/{m[1]}.csv")


def pogoh():
    for r in resources("pogoh-trip-data"):
        m = re.search(r"([A-Za-z]+) (\d{4})$", r["name"].strip())
        if m and int(m[2]) in YEARS:
            month = datetime.strptime(f"{m[1]} {m[2]}", "%B %Y").strftime("%Y-%m")
            fetch(r["url"], f"{RAW}/pogoh/trips_{month}.xlsx")
    for r in resources("station-locations"):
        m = re.search(r"([A-Za-z]+) (\d{4})$", r["name"].strip())
        if m:
            month = datetime.strptime(f"{m[1]} {m[2]}", "%B %Y").strftime("%Y-%m")
            fetch(r["url"], f"{RAW}/pogoh/stations_{month}.xlsx")


def gtfs():
    (picks,) = [r for r in resources("prt-schedule-period-lookup") if r.get("format") == "CSV"]
    fetch(picks["url"], f"{RAW}/prt/picks.csv")
    p = pd.read_csv(f"{RAW}/prt/picks.csv", dtype={"pickID": str})
    live = p[(p.pickEnd >= f"{YEARS[0]}-01-01") & (p.pickStart <= f"{YEARS[-1]}-12-31")]
    feeds = {}  # pick -> latest HastusClever feed for that pick
    for r in resources("gtfs-archive"):
        m = re.fullmatch(r"GTFS_(\d{4})_(\d{8})_HastusClever", r["name"].strip())
        if m and m[1] in set(live.pickID) and m[2] > feeds.get(m[1], ("",))[0]:
            feeds[m[1]] = (m[2], r["url"])
    for pick, (_, url) in sorted(feeds.items()):
        fetch(url, f"{RAW}/prt/gtfs_{pick}.zip")
    print("picks without a HastusClever feed:", sorted(set(live.pickID) - set(feeds)))


def osm():
    import osmnx as ox
    out = f"{RAW}/osm"
    os.makedirs(out, exist_ok=True)
    ox.settings.useful_tags_way += ["sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right"]
    city = ox.geocode_to_gdf("Pittsburgh, Pennsylvania, USA")
    city[["geometry"]].to_file(f"{out}/city.geojson")
    if not os.path.exists(f"{out}/drive.graphml"):
        ox.save_graphml(ox.graph_from_polygon(city.geometry.iloc[0], network_type="drive"),
                        f"{out}/drive.graphml")
    if not os.path.exists(f"{out}/pedestrian.geojson"):
        tags = {"footway": ["sidewalk", "crossing"], "highway": ["crossing", "traffic_signals"]}
        f = ox.features_from_polygon(city.geometry.iloc[0], tags).reset_index()
        keep = [c for c in ("element", "id", "highway", "footway", "crossing", "geometry") if c in f]
        f[keep].to_file(f"{out}/pedestrian.geojson")


SOURCES = {"crashes": crashes, "pogoh": pogoh, "gtfs": gtfs, "osm": osm}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    for name in parser.parse_args().only:
        SOURCES[name]()
