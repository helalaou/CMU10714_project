"""Figures and tables for the METR-LA results (used by the report notebook).

Run from the repository root to write the figure next to the recorded runs:

    python3 apps/report_figures.py

Each run of `apps/speed_forecast.py` leaves a JSON file in results/. This
module reads those files, prints the accuracy table, and draws the validation
curves. All figures are drawn here from our own measurements.
"""

import glob
import json
import os

# run name (file suffix) -> label, color, marker; fixed so a run keeps its color
RUNS = {
    "sparse_gcn_root": ("graph, self + neighbor weights", "#257de0", "o"),
    "sparse_gcn": ("graph, plain GCN", "#f47230", "s"),
    "identity": ("no graph (A = I)", "#00b894", "^"),
}
HORIZONS = ("15min", "30min", "60min")
TEXT, GRID = "#191919", "#e6e6e6"


def load_runs(results_dir="results"):
    """Return {run name: result dict} for every recorded METR-LA run."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "metr_la_*.json"))):
        name = os.path.basename(path)[len("metr_la_") : -len(".json")]
        with open(path) as handle:
            runs[name] = json.load(handle)
    return runs


def accuracy_table(runs):
    """Rows of (method, MAE at 15/30/60 min, RMSE at 15/30/60 min) on the test split."""
    rows = []
    reference = next(iter(runs.values()))["baselines"]
    for key, label in (("historical_average", "historical average"), ("last_value", "last value")):
        rows.append((label, reference[key]))
    for name, (label, _, _) in RUNS.items():
        if name in runs:
            rows.append((f"SpeedSTGNN, {label}", runs[name]["test"]))
    return [
        (label, [metrics[f"mae_{h}"] for h in HORIZONS], [metrics[f"rmse_{h}"] for h in HORIZONS])
        for label, metrics in rows
    ]


def print_accuracy_table(runs):
    header = f"{'method':<46}" + "".join(f"{'MAE ' + h:>11}" for h in HORIZONS)
    header += "".join(f"{'RMSE ' + h:>12}" for h in HORIZONS)
    print(header)
    print("-" * len(header))
    for label, mae, rmse in accuracy_table(runs):
        print(f"{label:<46}" + "".join(f"{v:>11.2f}" for v in mae) + "".join(f"{v:>12.2f}" for v in rmse))


def plot_validation_curves(runs, path=None):
    """Validation MAE (mean of the three horizons) after each epoch, one line per run."""
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    ends = []  # (final value, final epoch) of each line, for the end labels
    for name, (label, color, marker) in RUNS.items():
        if name not in runs:
            continue
        history = runs[name]["history"]
        epochs = [h["epoch"] for h in history]
        val = [h["val_mae_mph"] for h in history]
        axis.plot(epochs, val, marker=marker, color=color, lw=2, ms=6, label=label)
        ends.append((val[-1], epochs[-1]))
    # Label each line's final value. Two lines that end close together get
    # their labels pushed apart (one above, one below) so they stay readable.
    ends.sort()
    for k, (value, epoch) in enumerate(ends):
        crowded_above = k + 1 < len(ends) and ends[k + 1][0] - value < 0.2 and ends[k + 1][1] == epoch
        crowded_below = k > 0 and value - ends[k - 1][0] < 0.2 and ends[k - 1][1] == epoch
        dy = -11 if crowded_above else (5 if crowded_below else -3)
        axis.annotate(f"{value:.2f}", (epoch, value), textcoords="offset points",
                      xytext=(8, dy), color=TEXT, fontsize=10)
    axis.set_xlabel("epoch (150 steps of 16 windows)")
    axis.set_ylabel("validation MAE (mph)")
    axis.set_title("METR-LA: validation error during training", loc="left", fontsize=12, pad=12)
    axis.grid(True, color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.margins(x=0.08, y=0.1)
    axis.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, facecolor="white")
    return fig


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    recorded = load_runs()
    print_accuracy_table(recorded)
    plot_validation_curves(recorded, os.path.join("results", "metr_la_validation.png"))
    print("wrote results/metr_la_validation.png")
