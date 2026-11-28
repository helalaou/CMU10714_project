"""Traffic speed forecasting on METR-LA with SpeedSTGNN (Task 8).

Run from the repository root, after `make` and `python3 apps/prepare_metr_la.py`:

    python3 apps/speed_forecast.py --graph sparse --conv gcn-root   # the model
    python3 apps/speed_forecast.py --graph sparse --conv gcn        # plain GCN ablation
    python3 apps/speed_forecast.py --graph identity --conv gcn      # graph removed

Task: from the last hour of readings (12 steps of 5 minutes) at all 207
sensors, predict the next hour (12 steps). We report mean absolute error in
mph at 15, 30 and 60 minutes ahead on the last 20% of the timeline, ignoring
missing readings, which is the standard METR-LA protocol.

Mini-batching through sparsity. `spmm` takes one (n, n) matrix, and a model
call takes one graph. To train on B windows at once we treat them as one
graph of B disconnected copies: the adjacency becomes the block-diagonal
matrix I_B (x) A. Stored sparsely this costs B times the memory of A. Stored
densely it would cost B^2 times, which is why this trick depends on Task 1-3.

Baselines:
  * historical average: the mean training speed of each sensor at the same
    weekday and time of day
  * last value: repeat the most recent reading
  * identity graph (`--graph identity --conv gcn`): SpeedSTGNN with A = I, so
    each sensor only sees its own history. The gap to `--graph sparse` is what
    the graph contributes.
  * plain GCN (`--conv gcn`): neighbors and self share one weight matrix.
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
from needle import ops
from needle.ops import SparseTensor

from crash_forecast import normalize_adjacency_coo

LOOKBACK = 12  # input steps (1 hour)
HORIZON = 12  # output steps (1 hour)
REPORT_STEPS = {"15min": 2, "30min": 5, "60min": 11}  # index into the horizon axis
STEPS_PER_DAY = 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY


######################################################################
# Data
######################################################################


class SpeedData:
    """METR-LA speeds, split in time, with the statistics the model needs."""

    def __init__(self, speeds, train_frac=0.7, val_frac=0.1):
        self.speeds = speeds  # (T, N) mph, 0 = missing
        self.T, self.N = speeds.shape
        starts = np.arange(self.T - LOOKBACK - HORIZON + 1)  # first input step of each window
        n_train = int(train_frac * len(starts))
        n_val = int(val_frac * len(starts))
        # Chronological split: a random one would leak the future into training.
        self.train = starts[:n_train]
        self.val = starts[n_train : n_train + n_val]
        self.test = starts[n_train + n_val :]

        # z-score with training statistics over observed readings only
        train_speeds = speeds[: self.train[-1] + LOOKBACK]
        observed = train_speeds[train_speeds > 0]
        self.mean, self.std = float(observed.mean()), float(observed.std())
        self.time_of_day = (np.arange(self.T) % STEPS_PER_DAY) / STEPS_PER_DAY

    def batch(self, starts):
        """Build one batch of B windows as a single graph of B * N nodes.

        Returns
            x      (LOOKBACK, B * N, 2)  standardized speed (0 where missing) and time of day
            y      (B * N, HORIZON)      standardized target speeds
            y_mph  (B * N, HORIZON)      targets in mph, 0 = missing
        Node b * N + i is sensor i in window b, which matches I_B (x) A.
        """
        B = len(starts)
        steps_in = starts[:, None] + np.arange(LOOKBACK)[None, :]  # (B, L)
        steps_out = starts[:, None] + LOOKBACK + np.arange(HORIZON)[None, :]  # (B, H)
        raw_in = self.speeds[steps_in]  # (B, L, N)
        speed = np.where(raw_in > 0, (raw_in - self.mean) / self.std, 0.0)
        clock = np.broadcast_to(self.time_of_day[steps_in][:, :, None], raw_in.shape)
        x = np.stack([speed, clock], axis=-1)  # (B, L, N, 2)
        x = x.transpose(1, 0, 2, 3).reshape(LOOKBACK, B * self.N, 2)
        y_mph = self.speeds[steps_out].transpose(0, 2, 1).reshape(B * self.N, HORIZON)
        y = (y_mph - self.mean) / self.std
        return x.astype(np.float32), y.astype(np.float32), y_mph.astype(np.float32)


def batched_adjacency(rows, cols, vals, n, batch_size, kind, device):
    """Return I_B (x) A as a SparseTensor (or a dense Tensor for kind='dense').

    kind: 'sparse'   normalized graph, CSR, propagated with SpMM
          'dense'    the same matrix stored densely, propagated with MatMul
          'identity' no graph: A = I
    """
    if kind == "identity":
        rows = cols = np.arange(n)
        vals = np.ones(n, dtype=np.float32)
    else:
        rows, cols, vals, _ = normalize_adjacency_coo(rows, cols, vals, n)
    offsets = np.repeat(np.arange(batch_size) * n, len(rows))
    big_rows = np.tile(rows, batch_size) + offsets
    big_cols = np.tile(cols, batch_size) + offsets
    big_vals = np.tile(vals, batch_size)
    size = n * batch_size
    A = SparseTensor.from_coo(big_rows, big_cols, big_vals, (size, size), device=device)
    return A.to_dense() if kind == "dense" else A


######################################################################
# Loss and metrics
######################################################################


def masked_mae_loss(pred, target, mask):
    """Mean |pred - target| over observed entries. needle has no abs op, so
    |x| is written as relu(x) + relu(-x)."""
    error = pred - target
    return nn.masked_mean(ops.relu(error) + ops.relu(-error), mask)


def error_by_horizon(pred_mph, y_mph):
    """MAE and RMSE in mph at each reported horizon, ignoring missing targets."""
    out = {}
    for name, step in REPORT_STEPS.items():
        observed = y_mph[:, step] > 0
        error = pred_mph[:, step][observed] - y_mph[:, step][observed]
        out[f"mae_{name}"] = float(np.abs(error).mean())
        out[f"rmse_{name}"] = float(np.sqrt((error**2).mean()))
    return out


def predict(model, A, data, starts, batch_size, device):
    """Model predictions in mph for the given window starts (whole batches only)."""
    model.eval()
    preds, targets = [], []
    for i in range(0, len(starts) - batch_size + 1, batch_size):
        x, _, y_mph = data.batch(starts[i : i + batch_size])
        out = model(A, ndl.Tensor(x, device=device, requires_grad=False))
        preds.append(out.numpy() * data.std + data.mean)
        targets.append(y_mph)
    return np.concatenate(preds), np.concatenate(targets)


def baseline_metrics(data, starts):
    """Historical-average and last-value baselines on the given windows."""
    # mean observed training speed per (time-of-week slot, sensor)
    train_end = data.train[-1] + LOOKBACK
    slots = np.arange(data.T) % STEPS_PER_WEEK
    total = np.zeros((STEPS_PER_WEEK, data.N))
    count = np.zeros((STEPS_PER_WEEK, data.N))
    observed = data.speeds[:train_end] > 0
    np.add.at(total, slots[:train_end], np.where(observed, data.speeds[:train_end], 0.0))
    np.add.at(count, slots[:train_end], observed)
    profile = np.where(count > 0, total / np.maximum(count, 1), data.mean)

    steps_out = starts[:, None] + LOOKBACK + np.arange(HORIZON)[None, :]  # (W, H)
    y_mph = data.speeds[steps_out].transpose(0, 2, 1).reshape(-1, HORIZON)
    historical = profile[slots[steps_out]].transpose(0, 2, 1).reshape(-1, HORIZON)
    last = data.speeds[starts + LOOKBACK - 1]  # (W, N)
    last = np.where(last > 0, last, data.mean).reshape(-1, 1).repeat(HORIZON, axis=1)
    return {
        "historical_average": error_by_horizon(historical, y_mph),
        "last_value": error_by_horizon(last, y_mph),
    }


######################################################################
# Training
######################################################################


def train(args):
    device = ndl.cpu()
    np.random.seed(args.seed)

    graph = np.load(os.path.join(args.data, "metr_la_graph.npz"))
    speeds = np.load(os.path.join(args.data, "metr_la_speeds.npz"))["speeds"]
    data = SpeedData(speeds)
    A = batched_adjacency(
        graph["rows"], graph["cols"], graph["vals"], int(graph["n"]), args.batch_size, args.graph, device
    )

    model = nn.SpeedSTGNN(2, hidden=args.hidden, horizon=HORIZON, device=device,
                          root_weight=args.conv == "gcn-root")
    opt = ndl.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_params = int(sum(np.prod(p.shape) for p in model.parameters()))
    print(f"graph={args.graph}  conv={args.conv}  batched nodes={A.shape[0]}  parameters={n_params}", flush=True)

    history = []
    best_val, best_params = float("inf"), None
    val_starts = data.val[:: max(1, len(data.val) // (args.val_batches * args.batch_size))]
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, tick = [], time.perf_counter()
        for _ in range(args.steps_per_epoch):
            starts = np.random.choice(data.train, args.batch_size, replace=False)
            x, y, y_mph = data.batch(starts)
            mask = ndl.Tensor((y_mph > 0).astype(np.float32), device=device, requires_grad=False)
            pred = model(A, ndl.Tensor(x, device=device, requires_grad=False))
            loss = masked_mae_loss(pred, ndl.Tensor(y, device=device, requires_grad=False), mask)
            opt.reset_grad()
            loss.backward()
            opt.step()
            # keep a float, not the Tensor, so the step's graph can be freed
            losses.append(float(loss.numpy()) * data.std)
            # backward() stores each node's gradient on the node, and that gradient's
            # graph points back at the node. Reference counting cannot free such a
            # cycle, and one step holds about 1 GB of arrays, so collect it now.
            del pred, loss
            gc.collect()
        seconds = time.perf_counter() - tick

        val = error_by_horizon(*predict(model, A, data, val_starts, args.batch_size, device))
        val_mae = float(np.mean([val[f"mae_{name}"] for name in REPORT_STEPS]))
        history.append(
            {"epoch": epoch, "train_mae_mph": float(np.mean(losses)), "val_mae_mph": val_mae,
             "seconds_per_step": seconds / args.steps_per_epoch}
        )
        print(
            f"epoch {epoch:2d}  train MAE {history[-1]['train_mae_mph']:.3f}  "
            f"val MAE {val_mae:.3f} mph  {history[-1]['seconds_per_step']:.2f} s/step", flush=True
        )
        if val_mae < best_val:  # keep the best epoch's weights
            best_val, best_params = val_mae, [p.numpy().copy() for p in model.parameters()]

    for p, saved in zip(model.parameters(), best_params):
        p.data = ndl.Tensor(saved, device=device, requires_grad=False)

    test_starts = data.test if args.test_batches <= 0 else data.test[
        :: max(1, len(data.test) // (args.test_batches * args.batch_size))
    ]
    test = error_by_horizon(*predict(model, A, data, test_starts, args.batch_size, device))
    usable = test_starts[: len(test_starts) // args.batch_size * args.batch_size]
    result = {
        "graph": args.graph,
        "conv": args.conv,
        "config": vars(args),
        "parameters": n_params,
        "adjacency_nnz": getattr(A, "nnz", None),
        "history": history,
        "test": test,
        "baselines": baseline_metrics(data, usable),
        "test_windows": int(len(usable)),
    }
    os.makedirs(args.out, exist_ok=True)
    name = "identity" if args.graph == "identity" else f"{args.graph}_{args.conv.replace('-', '_')}"
    path = os.path.join(args.out, f"metr_la_{name}.json")
    with open(path, "w") as handle:
        json.dump(result, handle, indent=2)
    print("test:", json.dumps(test), flush=True)
    print(f"wrote {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--graph", choices=["sparse", "dense", "identity"], default="sparse")
    parser.add_argument("--conv", choices=["gcn", "gcn-root"], default="gcn-root",
                        help="gcn: A H W.  gcn-root: H W_root + A H W (separate self weight)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=150)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--test-batches", type=int, default=0, help="0 = the whole test split")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
