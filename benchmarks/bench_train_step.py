"""Time one METR-LA training step with a sparse and with a dense adjacency.

Run from the repository root, after `python3 apps/prepare_metr_la.py`:

    python3 benchmarks/bench_train_step.py

Both runs use the same model, the same batch and the same block-diagonal
adjacency I_B (x) A. The only difference is how the matrix is stored and
multiplied: a SparseTensor through SpMM, or a dense Tensor through MatMul.
Writes results/train_step.json.
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

sys.path.append("./python")
sys.path.append("./apps")

import needle as ndl
import needle.nn as nn

import speed_forecast


def time_steps(kind, graph, data, batch_size, hidden, steps, device):
    """Median seconds per training step (forward, backward, Adam update)."""
    np.random.seed(0)
    A = speed_forecast.batched_adjacency(
        graph["rows"], graph["cols"], graph["vals"], int(graph["n"]), batch_size, kind, device
    )
    model = nn.SpeedSTGNN(2, hidden=hidden, horizon=speed_forecast.HORIZON, device=device, root_weight=True)
    opt = ndl.optim.Adam(model.parameters(), lr=1e-3)
    times = []
    for step in range(steps + 1):  # the first step is a warm-up and is not counted
        x, y, y_mph = data.batch(np.random.choice(data.train, batch_size, replace=False))
        mask = ndl.Tensor((y_mph > 0).astype(np.float32), device=device, requires_grad=False)
        start = time.perf_counter()
        pred = model(A, ndl.Tensor(x, device=device, requires_grad=False))
        loss = speed_forecast.masked_mae_loss(pred, ndl.Tensor(y, device=device, requires_grad=False), mask)
        opt.reset_grad()
        loss.backward()
        opt.step()
        if step > 0:
            times.append(time.perf_counter() - start)
        del pred, loss
        gc.collect()
    size = A.shape[0]
    stored_bytes = A.array.nbytes if kind == "sparse" else 4 * size * size
    return {"seconds_per_step": float(np.median(times)), "adjacency_bytes": int(stored_bytes), "nodes": int(size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    device = ndl.cpu()
    graph = np.load(os.path.join(args.data, "metr_la_graph.npz"))
    data = speed_forecast.SpeedData(np.load(os.path.join(args.data, "metr_la_speeds.npz"))["speeds"])
    result = {"batch_size": args.batch_size, "hidden": args.hidden}
    for kind in ("sparse", "dense"):
        result[kind] = time_steps(kind, graph, data, args.batch_size, args.hidden, args.steps, device)
        print(kind, result[kind], flush=True)
    result["speedup"] = result["dense"]["seconds_per_step"] / result["sparse"]["seconds_per_step"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_step.json"), "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"dense / sparse = {result['speedup']:.1f}x")


if __name__ == "__main__":
    main()
