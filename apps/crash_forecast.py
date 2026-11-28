"""Pedestrian crash forecasting on the sidewalk graph (Tasks 7-8, crash
application).

Data contract (produced by your Task 7 preprocessing; keep data/*.npz out of git)
-------------------------------------------------------------------------------
data/sidewalk_graph.npz      README graph format: rows, cols, vals (COO), n
data/crash_panel.npz
    X_static  (N, F_s)        float32, raw (standardized below with TRAIN stats)
    X_dyn     (T, N, F_d)     float32, raw per-period dynamic features
    Y         (T, N, 2)       int, counts: [:, :, 0] all ped crashes,
                                            [:, :, 1] KSI ped crashes
    days      (T,)            int, days in each period (offset)
    mask      (T, N)          {0,1}, 1 where the node is observed that period
    periods   (T,)            str, e.g. "2019-01"
"""
import gc
import sys
from typing import Dict, Iterator, Tuple

import numpy as np

sys.path.append("./python")
import needle as ndl
import needle.nn as nn


# ---------------------------------------------------------------------------
# Provided utilities (no TODOs)
# ---------------------------------------------------------------------------
def normalize_adjacency_coo(rows, cols, vals, n, add_self_loops=True):
    """A = D^{-1/2} (A_raw + I) D^{-1/2}, in and out as COO arrays, so the
    result can be fed to SparseNDArray.from_coo or densified for the
    placeholder. Duplicate (row, col) entries are summed."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    if add_self_loops:
        idx = np.arange(n)
        rows, cols = np.concatenate([rows, idx]), np.concatenate([cols, idx])
        vals = np.concatenate([vals, np.ones(n)])
    # merge duplicates
    key = rows * n + cols
    uniq, inv = np.unique(key, return_inverse=True)
    vals = np.bincount(inv, weights=vals)
    rows, cols = uniq // n, uniq % n
    deg = np.bincount(rows, weights=vals, minlength=n)
    d = np.zeros(n)
    d[deg > 0] = deg[deg > 0] ** -0.5
    return rows, cols, (d[rows] * vals * d[cols]).astype(np.float32), n


def adjacency_for_model(rows, cols, vals, n, device=None):
    """Returns what GraphConv expects as A: a SparseTensor (Task 3). The
    dense branch only runs if the sparse module is missing."""
    try:
        from needle.ops.ops_sparse import SparseTensor  # Task 3
        return SparseTensor.from_coo(rows, cols, vals, (n, n), device=device)
    except ImportError:
        dense = np.zeros((n, n), dtype=np.float32)
        dense[rows, cols] = vals
        return ndl.Tensor(dense, device=device, requires_grad=False)


def standardize(X, train_slice, axis):
    """z-score with TRAIN statistics only (no leakage from val/test)."""
    mu = X[train_slice].mean(axis=axis, keepdims=True)
    sd = X[train_slice].std(axis=axis, keepdims=True) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def temporal_split(T, lookback, val_frac=0.15, test_frac=0.15):
    """Target indices for each split. Never split randomly: crash data is
    autocorrelated in time, and a random split leaks the future."""
    targets = np.arange(lookback, T)
    n_test = int(round(test_frac * len(targets)))
    n_val = int(round(val_frac * len(targets)))
    return (targets[: len(targets) - n_val - n_test],
            targets[len(targets) - n_val - n_test: len(targets) - n_test],
            targets[len(targets) - n_test:])


def windows(X_dyn, Y, days, mask, targets, lookback, add_lagged_counts=True,
            shuffle=False) -> Iterator[Tuple[np.ndarray, ...]]:
    """Yields one full-graph sample per target period t:
        x_dyn (L, N, F_d [+2]), y (N, 2), log_offset (N,), m (N,)
    Inputs cover periods [t-L, t). Lagged counts (log1p) are appended as
    dynamic features; they only ever come from periods before t."""
    order = np.random.permutation(targets) if shuffle else targets
    N = X_dyn.shape[1]
    for t in order:
        x = X_dyn[t - lookback: t]
        if add_lagged_counts:
            x = np.concatenate([x, np.log1p(Y[t - lookback: t]).astype(np.float32)], axis=-1)
        yield (x.astype(np.float32), Y[t].astype(np.float32),
               np.full(N, np.log(days[t]), dtype=np.float32), mask[t].astype(np.float32))


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-12)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.mean(term - (y - mu)))


def hotspot_metrics(y_sum, mu_sum, k):
    """Ranking metrics over a horizon (e.g. the whole test year), which is
    how a safety agency would use the forecast.
        precision@k: share of the top-k predicted nodes with >= 1 crash
        capture@k:   share of all crashes that fall in the top-k predicted
    """
    top = np.argsort(-mu_sum)[:k]
    return {f"precision@{k}": float((y_sum[top] > 0).mean()),
            f"capture@{k}": float(y_sum[top].sum() / max(y_sum.sum(), 1))}


def historical_average_baseline(Y, train_targets, eval_targets, days):
    """Baseline 1: per-node train-period mean daily rate x days."""
    rate = Y[train_targets].sum(0) / days[train_targets].sum()        # (N, 2)
    return np.stack([rate * days[t] for t in eval_targets])          # (T_eval, N, 2)


# ---------------------------------------------------------------------------
# Question 5: training and evaluation
# ---------------------------------------------------------------------------
def train_epoch(model, opt, A, X_static, X_dyn, Y, days, mask, targets, lookback,
                loss_fn, ksi_weight=1.0, device=None) -> float:
    """
    One pass over the shuffled training targets, one optimizer step per
    target period (full graph per step).

        loss = loss_fn(log_rate_all, y_all, m) + ksi_weight * loss_fn(log_rate_ksi, y_ksi, m)

    Returns the mean loss over steps.

    Hints:
      * model.train(); for each sample from windows(..., shuffle=True), wrap
        the numpy arrays as ndl.Tensor(..., device=device, requires_grad=False).
      * opt.reset_grad(); loss.backward(); opt.step()
      * Call .detach() / .numpy() on the loss before accumulating, or the
        graph of every step stays alive in memory.
    """
    ### BEGIN YOUR SOLUTION
    model.train()
    constant = lambda array: ndl.Tensor(array, device=device, requires_grad=False)
    x_static = constant(X_static)
    losses = []
    for x_dyn, y, log_offset, m in windows(X_dyn, Y, days, mask, targets, lookback, shuffle=True):
        log_all, log_ksi = model(A, x_static, constant(x_dyn), constant(log_offset))
        m = constant(m)
        loss = (loss_fn(log_all, constant(y[:, 0]), m)
                + ksi_weight * loss_fn(log_ksi, constant(y[:, 1]), m))
        opt.reset_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.numpy()))
        # backward() leaves node <-> gradient reference cycles that hold the
        # step's arrays; collect them so memory does not grow across steps
        del loss, log_all, log_ksi
        gc.collect()
    return float(np.mean(losses))
    ### END YOUR SOLUTION


def evaluate(model, A, X_static, X_dyn, Y, days, mask, targets, lookback,
             k=50, device=None) -> Dict[str, float]:
    """
    model.eval(); predict mu = exp(log_rate) for every target in `targets`.
    Return a dict with:
        deviance_all, deviance_ksi   (poisson_deviance on observed nodes)
        mae_all
        precision@k, capture@k       (hotspot_metrics on counts summed over targets, all crashes)
        precision@k_ksi, capture@k_ksi
    """
    ### BEGIN YOUR SOLUTION
    model.eval()
    constant = lambda array: ndl.Tensor(array, device=device, requires_grad=False)
    x_static = constant(X_static)
    ys, mus, ms = [], [], []
    for x_dyn, y, log_offset, m in windows(X_dyn, Y, days, mask, targets, lookback):
        log_all, log_ksi = model(A, x_static, constant(x_dyn), constant(log_offset))
        mus.append(np.exp(np.stack([log_all.numpy(), log_ksi.numpy()], axis=-1)))
        ys.append(y)
        ms.append(m)
    y, mu, m = np.stack(ys), np.stack(mus), np.stack(ms)        # (T_eval, N, 2), ..., (T_eval, N)
    seen = m > 0
    metrics = {
        "deviance_all": poisson_deviance(y[..., 0][seen], mu[..., 0][seen]),
        "deviance_ksi": poisson_deviance(y[..., 1][seen], mu[..., 1][seen]),
        "mae_all": float(np.abs(y[..., 0][seen] - mu[..., 0][seen]).mean()),
    }
    # hotspots: rank nodes by predicted count summed over the evaluation horizon
    y_sum, mu_sum = (y * m[..., None]).sum(0), (mu * m[..., None]).sum(0)
    metrics.update(hotspot_metrics(y_sum[:, 0], mu_sum[:, 0], k))
    metrics.update({f"{name}_ksi": value
                    for name, value in hotspot_metrics(y_sum[:, 1], mu_sum[:, 1], k).items()})
    return metrics
    ### END YOUR SOLUTION


def train(model, A, data, lookback=12, epochs=200, lr=1e-3, weight_decay=1e-4,
          patience=20, loss_fn=None, device=None):
    """
    Adam + early stopping on validation deviance_all. Keep the best epoch's
    parameters (copy p.numpy() for p in model.parameters()) and restore them
    at the end. Return (model, history).
    """
    ### BEGIN YOUR SOLUTION
    loss_fn = loss_fn if loss_fn is not None else nn.PoissonNLLLoss()
    train_targets, val_targets, _ = temporal_split(len(data["days"]), lookback)
    panel = (data["X_static"], data["X_dyn"], data["Y"], data["days"], data["mask"])
    opt = ndl.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history, best_deviance, best_params, stale = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, opt, A, *panel, train_targets, lookback, loss_fn, device=device)
        val = evaluate(model, A, *panel, val_targets, lookback, device=device)
        history.append({"epoch": epoch, "train_loss": train_loss, **val})
        if val["deviance_all"] < best_deviance:
            best_deviance, stale = val["deviance_all"], 0
            best_params = [p.numpy().copy() for p in model.parameters()]
        else:
            stale += 1
            if stale >= patience:
                break

    # restore the best epoch's weights
    for p, saved in zip(model.parameters(), best_params):
        p.data = ndl.Tensor(saved, device=device, requires_grad=False)
    return model, history
    ### END YOUR SOLUTION
