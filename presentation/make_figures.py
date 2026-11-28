"""Slide figures from recorded results (no training).  python3 presentation/make_figures.py"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

OUT = "presentation"
BLUE, ORANGE, MUTED, INK, SURFACE = "#2a78d6", "#eb6834", "#898781", "#0b0b0b", "#fcfcfb"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlesize": 14})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=INK, alpha=0.08); ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=200); plt.close(fig)


# 1. sparse vs dense scaling
b = pd.read_csv("results/spmm_scaling.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, cols, unit, title in ((a1, ("sparse_forward_s", "dense_forward_s"), 1e3, "Time per propagation step (ms)"),
                              (a2, ("sparse_bytes", "dense_bytes"), 2**20, "Adjacency memory (MB)")):
    for col, c, lab in zip(cols, (BLUE, ORANGE), ("sparse (ours)", "dense")):
        d = b.dropna(subset=[col])
        ax.plot(d.nodes, d[col] / unit if unit == 2**20 else d[col] * unit, "-o", color=c, lw=2, ms=6)
        ax.annotate(lab, (d.nodes.iloc[-1], (d[col].iloc[-1] / unit if unit == 2**20 else d[col].iloc[-1] * unit)),
                    xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title); ax.set_xlabel("graph nodes"); grid(ax, "both")
    ax.set_xlim(right=b.nodes.max() * 4)
a1.annotate("1,584× faster\nat 16,384 nodes", (16384, 50), ha="center", color=INK)
a2.annotate("4.2 MB vs 37 GB\nat 99,856 nodes", (3e4, 0.06), ha="center", color=INK)
save(fig, "fig1_sparse_scaling.png")

# 2. METR-LA accuracy
runs = {k: json.load(open(f"results/metr_la_{k}.json")) for k in ("sparse_gcn_root", "identity")}
hz = [15, 30, 60]
series = [("STGNN with graph", runs["sparse_gcn_root"]["test"], BLUE, "-o"),
          ("STGNN without graph", runs["identity"]["test"], ORANGE, "-s"),
          ("last value", runs["identity"]["baselines"]["last_value"], MUTED, "--"),
          ("historical average", runs["identity"]["baselines"]["historical_average"], MUTED, ":")]
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (lab, r, c, st) in enumerate(series):
    y = [r[f"mae_{h}min"] for h in hz]
    ax.plot(hz, y, st, color=c, lw=2, ms=7)
    ax.annotate(lab, (60, y[-1]), xytext=(8, (6, -6, 0, 0)[i]), textcoords="offset points", va="center", color=INK)
ax.set_xticks(hz, [f"{h} min" for h in hz]); ax.set_xlim(10, 95)
ax.set_ylabel("test MAE (mph)"); ax.set_title("METR-LA: next-hour speed forecasts (lower is better)"); grid(ax)
save(fig, "fig2_metr_la.png")

# 3. which crash features matter (adjusted rate ratios)
ft = json.load(open("results/pgh_feature_tests.json"))
labels = {"road_rank": "Road class", "log_bus_departures": "Bus departures", "crossings_30m": "Marked crossings ≤30 m",
          "crashes_prev_4q": "Crashes, previous year", "sidewalk_m_50m": "Sidewalk length ≤50 m",
          "sidewalk_tagged_share": "Streets tagged with sidewalk", "quarter_cos": "Winter quarter (Q4 vs Q2)",
          "street_count": "Streets meeting", "signals_30m": "Traffic signals ≤30 m", "log_pogoh_trips": "Bike-share trips",
          "no_sidewalk_share": "Streets tagged without sidewalk"}
rows = sorted(((labels[n], ft["association"][n]["adjusted"]) for n in labels), key=lambda t: t[1]["rr"])
fig, ax = plt.subplots(figsize=(8, 4.8))
for i, (lab, v) in enumerate(rows):
    c = BLUE if v["p"] < 0.05 / 39 else MUTED
    ax.plot([v["lo"], v["hi"]], [i, i], color=c, lw=2.5, solid_capstyle="round"); ax.plot(v["rr"], i, "o", color=c, ms=8)
ax.axvline(1, color=INK, lw=1, alpha=0.4)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xscale("log")
ax.set_xticks([0.6, 0.8, 1, 1.25, 1.5, 2], ["0.6", "0.8", "1", "1.25", "1.5", "2"]); ax.minorticks_off()
ax.set_xlabel("crash rate ratio per SD, adjusted for all others (95% CI)\ngray = not significant after Bonferroni")
fig.suptitle("Pittsburgh pedestrian crashes: what goes with risk", x=0.02, ha="left", fontweight="bold", fontsize=14)
grid(ax, "x")
save(fig, "fig3_crash_features.png")

# 4. hotspot capture on the test period
p = ft["prediction"]
bars = [("Constant rate", p["null (constant rate)"], MUTED), ("Best single feature", p["crossings_30m"], MUTED),
        ("Poisson regression, 13 features", p["static + dynamic + prev 4q"], MUTED),
        ("CrashSTGNN", p["CrashSTGNN sparse (one-step)"], BLUE),
        ("CrashSTGNN, no graph", p["CrashSTGNN identity (one-step)"], BLUE),
        ("CrashSTGNN + crash history", p["CrashSTGNN sparse_history (one-step)"], BLUE),
        ("Historical average", p["historical average"], MUTED)]
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (lab, v, c) in enumerate(bars):
    ax.barh(i, v["capture@100"], color=c, height=0.62)
    ax.annotate(f"{v['capture@100']:.0%}", (v["capture@100"], i), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK)
ax.set_yticks(range(len(bars)), [b_[0] for b_ in bars]); ax.invert_yaxis()
ax.set_xlim(0, 0.28); ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
ax.set_xlabel("share of test crashes at top-100 predicted intersections")
fig.suptitle("Hotspot ranking, 2024Q3–2025Q4 (181 crashes)", x=0.02, ha="left", fontweight="bold", fontsize=14)
grid(ax, "x")
save(fig, "fig4_hotspots.png")
# 6. slope, approach geometry and network position (adjusted rate ratios)
tp = json.load(open("results/pgh_topology_tests.json"))["association"]
labels = {"log_betweenness": "Betweenness (through-routes)", "closeness": "Closeness",
          "crossing_length_m": "Crosswalk length", "min_leg_angle": "Smallest angle between streets",
          "mean_leg_length_m": "Block length", "crossing_skew": "Crosswalk skew from 90°",
          "terrain_slope": "Terrain slope", "max_approach_grade": "Steepest approach grade",
          "downhill_approach": "Downhill approach grade"}
rows = sorted(((labels[k], tp[k]["adjusted"]) for k in labels), key=lambda t: t[1]["rr"])
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (lab, v) in enumerate(rows):
    c = BLUE if v["p"] < 0.05 / len(rows) else MUTED
    ax.plot([v["lo"], v["hi"]], [i, i], color=c, lw=2.5, solid_capstyle="round"); ax.plot(v["rr"], i, "o", color=c, ms=8)
ax.axvline(1, color=INK, lw=1, alpha=0.4)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xscale("log")
ax.set_xticks([0.7, 0.85, 1, 1.25, 1.5, 1.8], ["0.7", "0.85", "1", "1.25", "1.5", "1.8"]); ax.minorticks_off()
ax.set_xlabel("adjusted crash rate ratio per SD (95% CI)\n"
              "gray = not significant after Bonferroni")
fig.suptitle("Slope and approach angle don't raise risk; through-routes do", x=0.02, ha="left",
             fontweight="bold", fontsize=14)
grid(ax, "x")
save(fig, "fig6_topology.png")
print("wrote", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
