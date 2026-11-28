# Sparse Graph Learning in Needle: 90-second talk

Figures: `presentation/fig*.png` (regenerate with `python3 presentation/make_figures.py`; no training).

## 1. Problem (~15 s)
- Street networks are graphs. Needle stores the adjacency matrix densely: n² entries for a graph with only about 3n edges.
- At city scale (100k nodes) that is 37 GB for one matrix.

## 2. What we built (~20 s) — `fig1_sparse_scaling.png`
- CSR sparse arrays, a C++ SpMM kernel and an autodiff operator whose backward pass is also an SpMM.
- 4.2 MB instead of 37 GB; 1,584× faster per step at 16k nodes; 108 tests pass.

## 3. Does it train? METR-LA traffic (~15 s) — `fig2_metr_la.png`
- A spatiotemporal GNN trains end to end in needle, and the results replicate exactly.
- It beats both baselines at 15 and 30 minutes. The graph itself adds little.

## 4. Pittsburgh pedestrian crashes (~25 s) — `fig5_map.png`, `fig3_crash_features.png`
- 7,069 intersections × 44 quarters, built from public data: OSM sidewalks, PRT bus schedules, POGOH trips and PennDOT crashes.
- Risk concentrates at arterial intersections with bus service and marked crossings.
- Sidewalk tags track pedestrian exposure, not safety. Bike-share activity carries no signal.
- Optional, `fig6_topology.png`: steep or downhill approaches and skewed crosswalks are not riskier. Intersections on through-routes (high betweenness) are.

## 5. Takeaway (~15 s) — `fig4_hotspots.png`
- The model matches a 13-feature regression. Only crash history brings any model up to the historical average.
- The sparse path makes city-scale GNNs practical in needle. For crashes, the limit is data (about 1,300 training crashes), not model capacity.
