"""Tests for the model side (Tasks 5, 6, 8).  Run from the repo root:

    python -m pytest -v tests/test_graph_model.py

They pass against the dense spmm placeholder and must keep passing after
Task 9 swaps in the real SpMM.
"""
import sys

sys.path.append("./python")
sys.path.append("./apps")

import numpy as np
import pytest

import needle as ndl
import needle.nn as nn
from needle import ops

from crash_forecast import (adjacency_for_model, hotspot_metrics,
                            normalize_adjacency_coo, poisson_deviance)

np.random.seed(0)
DEV = ndl.cpu()  # init.* defaults to ndl.cpu(); keep every Tensor on it


def tensor(x, **kw):
    return ndl.Tensor(x, device=DEV, **kw)


def ring_graph(n):
    rows = np.concatenate([np.arange(n), (np.arange(n) + 1) % n])
    cols = np.concatenate([(np.arange(n) + 1) % n, np.arange(n)])
    return normalize_adjacency_coo(rows, cols, np.ones(2 * n), n)


def dense(rows, cols, vals, n):
    D = np.zeros((n, n), dtype=np.float32)
    D[rows, cols] = vals
    return D


# --------------------------------------------------------------- utilities
def test_normalize_adjacency_symmetric_and_rowsum():
    r, c, v, n = ring_graph(6)
    D = dense(r, c, v, n)
    np.testing.assert_allclose(D, D.T, atol=1e-6)
    # ring + self loop: every degree is 3, so every entry is 1/3
    np.testing.assert_allclose(D.sum(1), np.ones(n), atol=1e-6)


def test_poisson_deviance_zero_at_truth():
    y = np.array([0, 1, 3, 0])
    assert poisson_deviance(y, y + 1e-12) < 1e-6


def test_hotspot_metrics():
    y = np.array([5, 0, 0, 1, 0])
    mu = np.array([0.9, 0.1, 0.2, 0.8, 0.0])
    m = hotspot_metrics(y, mu, k=2)
    assert m["precision@2"] == 1.0 and m["capture@2"] == 1.0


# --------------------------------------------------------------- Question 1: GRU
def test_gru_cell_shapes():
    cell = nn.GRUCell(5, 7)
    h = cell(tensor(np.random.randn(4, 5).astype(np.float32)))
    assert h.shape == (4, 7)


def test_gru_matches_torch():
    torch = pytest.importorskip("torch")
    L, bs, I, H, K = 6, 3, 4, 5, 2
    x = np.random.randn(L, bs, I).astype(np.float32)
    h0 = np.random.randn(K, bs, H).astype(np.float32)
    ref = torch.nn.GRU(I, H, num_layers=K)
    model = nn.GRU(I, H, num_layers=K)
    for k in range(K):
        cell = model.gru_cells[k]
        cell.W_ih = nn.Parameter(getattr(ref, f"weight_ih_l{k}").detach().numpy().T, device=DEV)
        cell.W_hh = nn.Parameter(getattr(ref, f"weight_hh_l{k}").detach().numpy().T, device=DEV)
        cell.bias_ih = nn.Parameter(getattr(ref, f"bias_ih_l{k}").detach().numpy(), device=DEV)
        cell.bias_hh = nn.Parameter(getattr(ref, f"bias_hh_l{k}").detach().numpy(), device=DEV)
    out, h_n = model(tensor(x), tensor(h0))
    out_ref, h_ref = ref(torch.tensor(x), torch.tensor(h0))
    np.testing.assert_allclose(out.numpy(), out_ref.detach().numpy(), atol=1e-5)
    np.testing.assert_allclose(h_n.numpy(), h_ref.detach().numpy(), atol=1e-5)
    out.sum().backward()  # backward must run


# --------------------------------------------------------------- Question 2: GraphConv
@pytest.mark.parametrize("n,fin,fout", [(6, 4, 3), (10, 8, 8)])
def test_graphconv_2d(n, fin, fout):
    r, c, v, _ = ring_graph(n)
    A = adjacency_for_model(r, c, v, n, device=DEV)
    X = np.random.randn(n, fin).astype(np.float32)
    layer = nn.GraphConv(fin, fout)
    out = layer(A, tensor(X))
    W, b = layer.weight.numpy(), layer.bias.numpy().reshape(1, fout)
    np.testing.assert_allclose(out.numpy(), dense(r, c, v, n) @ X @ W + b, atol=1e-5)


def test_graphconv_3d_equals_per_timestep():
    n, T, fin, fout = 7, 4, 3, 5
    r, c, v, _ = ring_graph(n)
    A = adjacency_for_model(r, c, v, n, device=DEV)
    X = np.random.randn(n, T, fin).astype(np.float32)
    layer = nn.GraphConv(fin, fout)
    out = layer(A, tensor(X)).numpy()
    assert out.shape == (n, T, fout)
    W, b = layer.weight.numpy(), layer.bias.numpy()
    Ad = dense(r, c, v, n)
    for t in range(T):
        np.testing.assert_allclose(out[:, t], Ad @ X[:, t] @ W + b, atol=1e-5)


def test_graphconv_backward_weight_grad():
    n, fin, fout = 6, 3, 2
    r, c, v, _ = ring_graph(n)
    A = adjacency_for_model(r, c, v, n, device=DEV)
    X = np.random.randn(n, fin).astype(np.float32)
    layer = nn.GraphConv(fin, fout)
    layer(A, tensor(X)).sum().backward()
    # d/dW sum(A X W) = (A X)^T 1
    expected = (dense(r, c, v, n) @ X).T @ np.ones((n, fout), dtype=np.float32)
    np.testing.assert_allclose(layer.weight.grad.numpy(), expected, atol=1e-4)


# --------------------------------------------------------------- Question 3: encoders
def test_static_encoder_shape():
    n = 9
    r, c, v, _ = ring_graph(n)
    enc = nn.StaticEncoder(5, hidden=8, num_layers=2)
    enc.eval()
    out = enc(adjacency_for_model(r, c, v, n, device=DEV), tensor(np.random.randn(n, 5).astype(np.float32)))
    assert out.shape == (n, 8)


def test_st_encoder_shape():
    n, L, F = 9, 6, 4
    r, c, v, _ = ring_graph(n)
    enc = nn.STEncoder(F, hidden=8)
    enc.eval()
    out = enc(adjacency_for_model(r, c, v, n, device=DEV), tensor(np.random.randn(L, n, F).astype(np.float32)))
    assert out.shape == (n, 8)


# --------------------------------------------------------------- Question 4: losses
def test_poisson_nll():
    eta = np.random.randn(12).astype(np.float32)
    y = np.random.poisson(1.0, 12).astype(np.float32)
    m = (np.random.rand(12) > 0.3).astype(np.float32)
    got = nn.PoissonNLLLoss()(tensor(eta), tensor(y), tensor(m)).numpy()
    ref = ((np.exp(eta) - y * eta) * m).sum() / m.sum()
    np.testing.assert_allclose(got, ref, rtol=1e-5)


def test_negbin_nll_matches_scipy_up_to_constant():
    stats = pytest.importorskip("scipy.stats")
    from scipy.special import gammaln
    r = 2.0
    eta = np.random.randn(20).astype(np.float32)
    y = np.random.poisson(1.0, 20).astype(np.float32)
    got = nn.NegBinNLLLoss(r)(tensor(eta), tensor(y)).numpy()
    mu = np.exp(eta.astype(np.float64))
    full = -stats.nbinom.logpmf(y, r, r / (r + mu))
    const = -(gammaln(y + r) - gammaln(r) - gammaln(y + 1))
    np.testing.assert_allclose(got, (full - const).mean(), rtol=1e-4)


# --------------------------------------------------------------- Question 5: models
def test_crash_stgnn_forward_backward():
    n, L, Fs, Fd = 10, 12, 6, 5
    r, c, v, _ = ring_graph(n)
    A = adjacency_for_model(r, c, v, n, device=DEV)
    model = nn.CrashSTGNN(Fs, Fd, static_hidden=8, dynamic_hidden=8, hidden=16,
                          init_log_rate=np.log(0.01), init_ksi_logit=-2.0)
    off = tensor(np.full(n, np.log(30.0), dtype=np.float32), requires_grad=False)
    la, lk = model(A, tensor(np.random.randn(n, Fs).astype(np.float32)),
                   tensor(np.random.randn(L, n, Fd).astype(np.float32)), off)
    assert la.shape == (n,) and lk.shape == (n,)
    assert np.all(lk.numpy() <= la.numpy() + 1e-6), "lambda_ksi must not exceed lambda_all"
    y = tensor(np.zeros(n, dtype=np.float32))
    loss = nn.PoissonNLLLoss()(la, y) + nn.PoissonNLLLoss()(lk, y)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_speed_stgnn_shape():
    n, L, F = 8, 12, 2
    r, c, v, _ = ring_graph(n)
    model = nn.SpeedSTGNN(F, hidden=16, horizon=3)
    out = model(adjacency_for_model(r, c, v, n, device=DEV), tensor(np.random.randn(L, n, F).astype(np.float32)))
    assert out.shape == (n, 3)
