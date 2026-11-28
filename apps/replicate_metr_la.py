"""Re-run Hamza's recorded METR-LA runs and save the trained weights.

    python3 apps/prepare_metr_la.py          # once
    python3 apps/replicate_metr_la.py        # all three runs, ~20 min each
    python3 apps/replicate_metr_la.py --runs sparse_gcn_root

Each run reuses the exact config stored in results/metr_la_<run>.json and
calls apps/speed_forecast.train unchanged. Outputs go to results/replication/
(JSON in the same format, plus <run>_weights.npz), so the originals are kept.
"""
import argparse
import json
import os
import sys
from argparse import Namespace

import numpy as np

sys.path.append(os.path.dirname(__file__))
import speed_forecast as sf  # noqa: E402

RUNS = ("sparse_gcn_root", "identity", "sparse_gcn")


def replicate(run, out="results/replication"):
    config = json.load(open(f"results/metr_la_{run}.json"))["config"]
    config = {**config, "out": out}
    config.setdefault("conv", "gcn")

    # capture the model speed_forecast builds, so its best weights can be saved
    built, make = [], sf.nn.SpeedSTGNN
    sf.nn.SpeedSTGNN = lambda *a, **k: built.append(make(*a, **k)) or built[-1]
    try:
        result = sf.train(Namespace(**config))
    finally:
        sf.nn.SpeedSTGNN = make
    np.savez(os.path.join(out, f"{run}_weights.npz"),
             *[p.numpy() for p in built[-1].parameters()])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=list(RUNS), choices=RUNS)
    for run in parser.parse_args().runs:
        replicate(run)
