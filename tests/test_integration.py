"""Integration tests (Task 9): the graph models running on the real SpMM op.

Run from the repository root:

    python3 -m pytest tests/test_integration.py

`tests/test_sparse.py` checks the SpMM op alone and `tests/test_graph_model.py`
checks the model modules. These tests check the two together: every model must
give the same numbers whether its adjacency is a SparseTensor (SpMM) or the
same matrix as a dense Tensor (MatMul), and the block-diagonal batching used
for training must equal running the windows one at a time.
"""

import sys

sys.path.append("./python")
sys.path.append("./apps")

import numpy as np
import pytest

import needle as ndl
import needle.nn as nn
from needle.ops import SparseTensor

import crash_forecast
from crash_forecast import normalize_adjacency_coo

DEV = ndl.cpu()


def constant(array):
    return ndl.Tensor(np.asarray(array, dtype=np.float32), device=DEV, requires_grad=False)


def ring_graph(n):
    rows = np.concatenate([np.arange(n), (np.arange(n) + 1) % n])
    cols = np.concatenate([(np.arange(n) + 1) % n, np.arange(n)])
    return normalize_adjacency_coo(rows, cols, np.ones(2 * n), n)


def sparse_and_dense(n):
    rows, cols, vals, _ = ring_graph(n)
    A = SparseTensor.from_coo(rows, cols, vals, (n, n), device=DEV)
    return A, A.to_dense()


def test_graph_module_uses_the_real_spmm():
    # Task 9: the dense placeholder is gone
    from needle.nn import nn_graph
    from needle.ops import ops_sparse

    assert nn_graph.spmm is ops_sparse.spmm
    A, _ = sparse_and_dense(5)
    out = nn.GraphConv(3, 2, device=DEV)(A, constant(np.ones((5, 3))))
    assert any(isinstance(node.op, ops_sparse.SpMM) for node in ndl.autograd.find_topo_sort([out]))


@pytest.mark.parametrize("shape", [(9, 4), (9, 6, 4)], ids=["2d", "3d"])
def test_graphconv_sparse_equals_dense(shape):
    A_sparse, A_dense = sparse_and_dense(shape[0])
    X = constant(np.random.default_rng(0).standard_normal(shape))
    layer = nn.GraphConv(shape[-1], 5, device=DEV)

    results = []
    for A in (A_sparse, A_dense):
        out = layer(A, X)
        (out * out).sum().backward()
        results.append((out.numpy(), layer.weight.grad.numpy(), layer.bias.grad.numpy()))
    for got, expected in zip(*results):
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_speed_model_sparse_equals_dense():
    n, lookback = 8, 6
    A_sparse, A_dense = sparse_and_dense(n)
    X = constant(np.random.default_rng(1).standard_normal((lookback, n, 2)))
    model = nn.SpeedSTGNN(2, hidden=8, horizon=3, device=DEV)
    model.eval()

    results = []
    for A in (A_sparse, A_dense):
        out = model(A, X)
        out.sum().backward()
        results.append([out.numpy()] + [p.grad.numpy() for p in model.parameters()])
    for got, expected in zip(*results):
        np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-5)


def test_block_diagonal_batch_equals_single_windows():
    """One call on I_B (x) A must equal B separate calls on A."""
    import speed_forecast

    n, lookback, batch = 6, 5, 3
    rows = np.concatenate([np.arange(n), (np.arange(n) + 1) % n])
    cols = np.concatenate([(np.arange(n) + 1) % n, np.arange(n)])
    vals = np.ones(2 * n, dtype=np.float32)
    A_one = speed_forecast.batched_adjacency(rows, cols, vals, n, 1, "sparse", DEV)
    A_batch = speed_forecast.batched_adjacency(rows, cols, vals, n, batch, "sparse", DEV)
    assert A_batch.shape == (batch * n, batch * n) and A_batch.nnz == batch * A_one.nnz

    model = nn.SpeedSTGNN(2, hidden=8, horizon=4, device=DEV)
    model.eval()
    windows = np.random.default_rng(2).standard_normal((batch, lookback, n, 2)).astype(np.float32)
    stacked = windows.transpose(1, 0, 2, 3).reshape(lookback, batch * n, 2)
    together = model(A_batch, constant(stacked)).numpy().reshape(batch, n, 4)
    for b in range(batch):
        alone = model(A_one, constant(windows[b])).numpy()
        np.testing.assert_allclose(together[b], alone, rtol=1e-4, atol=1e-5)


def synthetic_crash_panel(n=12, periods=30, seed=3):
    """A small random panel in the crash_forecast.py data contract.

    Synthetic on purpose: it only exercises the training code path. Counts are
    Poisson with a rate driven by one static feature, so there is signal to fit.
    """
    rng = np.random.default_rng(seed)
    X_static = rng.standard_normal((n, 4)).astype(np.float32)
    X_dyn = rng.standard_normal((periods, n, 3)).astype(np.float32)
    days = np.full(periods, 30)
    rate = 0.05 * np.exp(0.8 * X_static[:, 0])  # crashes per node per day
    all_crashes = rng.poisson(rate[None, :] * days[:, None])
    severe = rng.binomial(all_crashes, 0.2)
    return {
        "X_static": X_static,
        "X_dyn": X_dyn,
        "Y": np.stack([all_crashes, severe], axis=-1),
        "days": days,
        "mask": np.ones((periods, n), dtype=np.float32),
    }


def test_crash_training_loop_runs_and_improves():
    np.random.seed(0)
    data = synthetic_crash_panel()
    n = data["X_static"].shape[0]
    A = crash_forecast.adjacency_for_model(*ring_graph(n), device=DEV)
    assert isinstance(A, SparseTensor)

    lookback = 6
    train_targets, val_targets, _ = crash_forecast.temporal_split(len(data["days"]), lookback)
    base_rate = data["Y"][train_targets, :, 0].sum() / (data["days"][train_targets].sum() * n)
    model = nn.CrashSTGNN(
        4, 3 + 2, static_hidden=8, dynamic_hidden=8, hidden=16, dropout=0.0,
        init_log_rate=float(np.log(base_rate)), init_ksi_logit=float(np.log(0.2 / 0.8)), device=DEV,
    )
    panel = (data["X_static"], data["X_dyn"], data["Y"], data["days"], data["mask"])
    before = crash_forecast.evaluate(model, A, *panel, val_targets, lookback, k=3, device=DEV)
    model, history = crash_forecast.train(model, A, data, lookback=lookback, epochs=8, lr=1e-2, device=DEV)
    after = crash_forecast.evaluate(model, A, *panel, val_targets, lookback, k=3, device=DEV)

    assert len(history) >= 1 and {"train_loss", "deviance_all", "mae_all"} <= set(history[0])
    assert {"deviance_ksi", "precision@3", "capture@3", "precision@3_ksi", "capture@3_ksi"} <= set(after)
    assert after["deviance_all"] < before["deviance_all"]


def test_graphconv_root_weight_adds_a_self_term():
    n = 7
    A_sparse, A_dense = sparse_and_dense(n)
    X = np.random.default_rng(4).standard_normal((n, 3)).astype(np.float32)
    layer = nn.GraphConv(3, 4, device=DEV, root_weight=True)
    expected = (
        X @ layer.root.numpy() + A_dense.numpy() @ X @ layer.weight.numpy() + layer.bias.numpy()
    )
    np.testing.assert_allclose(layer(A_sparse, constant(X)).numpy(), expected, rtol=1e-4, atol=1e-5)
    # the 3D path must agree with the 2D path at every time step
    X3 = np.stack([X, 2 * X], axis=1)
    out3 = layer(A_sparse, constant(X3)).numpy()
    np.testing.assert_allclose(out3[:, 0], expected, rtol=1e-4, atol=1e-5)
    assert len(layer.parameters()) == 3
