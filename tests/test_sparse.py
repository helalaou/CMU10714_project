"""Tests for sparse storage, the SpMM kernels, and the SpMM autodiff op.

Run from the repository root, after `make`:

    python3 -m pytest tests/test_sparse.py

Every test runs on both CPU devices: `cpu` (the C++ kernels) and `cpu_numpy`
(the NumPy reference kernels). The acceptance criteria are:

  1. storage: COO -> CSR -> dense round trips exactly
  2. forward: SpMM equals the dense product
  3. backward: the SpMM gradient equals both a numerical gradient and the
     gradient needle computes through the dense MatMul path
"""

import sys

sys.path.append("./python")

import numpy as np
import pytest

import needle as ndl
from needle import backend_ndarray as nd
from needle.backend_ndarray import SparseNDArray
from needle.ops import SparseTensor, spmm

_DEVICES = [nd.cpu(), nd.cpu_numpy()]
_DEVICE_IDS = ["cpu", "cpu_numpy"]

# (rows, cols, density) of the random sparse operand; includes rectangular
# shapes and a fully empty matrix
_SPARSE_CASES = [(1, 1, 1.0), (8, 8, 0.3), (12, 5, 0.2), (5, 12, 0.2), (40, 40, 0.05), (6, 6, 0.0)]


def random_sparse(m, n, density, seed=0):
    """Dense float32 (m, n) array in which about `density` of the entries are nonzero."""
    rng = np.random.default_rng(seed)
    mask = rng.random((m, n)) < density
    return (mask * rng.standard_normal((m, n))).astype(np.float32)


def normalized_grid_adjacency(side):
    """D^-1/2 (A + I) D^-1/2 for a side x side grid graph, as COO lists.

    A grid is a small stand-in for a street or sidewalk network: every node has
    at most four neighbors, so the matrix has at most five entries per row.
    """
    n = side * side
    node = np.arange(n).reshape(side, side)
    right = np.stack([node[:, :-1].ravel(), node[:, 1:].ravel()])
    down = np.stack([node[:-1, :].ravel(), node[1:, :].ravel()])
    edges = np.concatenate([right, down], axis=1)
    rows = np.concatenate([edges[0], edges[1], np.arange(n)])  # both directions + self loops
    cols = np.concatenate([edges[1], edges[0], np.arange(n)])
    degree = np.bincount(rows, minlength=n).astype(np.float32)
    vals = 1.0 / np.sqrt(degree[rows] * degree[cols])
    return rows, cols, vals.astype(np.float32), n


######################################################################
# 1. Storage
######################################################################


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_from_coo_matches_documented_layout(device):
    # the worked example from the sparse_ndarray.py module docstring
    S = SparseNDArray.from_coo([2, 0, 2], [2, 0, 0], [9.0, 5.0, 7.0], (3, 3), device=device)
    np.testing.assert_array_equal(S.indptr, [0, 1, 1, 3])
    np.testing.assert_array_equal(S.indices, [0, 0, 2])
    np.testing.assert_array_equal(S.data, [5.0, 7.0, 9.0])
    assert S.shape == (3, 3) and S.nnz == 3
    assert S.indptr.dtype == np.int32 and S.indices.dtype == np.int32 and S.data.dtype == np.float32


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_from_coo_sums_duplicates(device):
    S = SparseNDArray.from_coo([0, 1, 0, 0], [1, 0, 1, 1], [1.0, 2.0, 3.0, 4.0], (2, 2), device=device)
    assert S.nnz == 2
    np.testing.assert_allclose(S.to_dense().numpy(), [[0.0, 8.0], [2.0, 0.0]])


@pytest.mark.parametrize("m,n,density", _SPARSE_CASES)
@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_dense_round_trip(device, m, n, density):
    D = random_sparse(m, n, density)
    S = SparseNDArray.from_dense(D, device=device)
    assert S.nnz == np.count_nonzero(D)
    assert S.to_dense().device == device
    np.testing.assert_array_equal(S.to_dense().numpy(), D)
    # from an NDArray as well as from NumPy
    np.testing.assert_array_equal(SparseNDArray.from_dense(nd.NDArray(D, device=device)).to_dense().numpy(), D)


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_coo_round_trip_in_shuffled_order(device):
    D = random_sparse(9, 7, 0.4)
    rows, cols = np.nonzero(D)
    order = np.random.default_rng(1).permutation(len(rows))
    S = SparseNDArray.from_coo(rows[order], cols[order], D[rows, cols][order], D.shape, device=device)
    out_rows, out_cols, out_vals = S.to_coo()
    np.testing.assert_array_equal(out_rows, rows)
    np.testing.assert_array_equal(out_cols, cols)
    np.testing.assert_array_equal(out_vals, D[rows, cols])


def test_memory_is_proportional_to_nnz():
    rows, cols, vals, n = normalized_grid_adjacency(50)
    S = SparseNDArray.from_coo(rows, cols, vals, (n, n))
    assert S.nbytes == 4 * (n + 1) + 8 * S.nnz
    assert S.nbytes < 0.01 * (n * n * 4)  # under 1% of the dense footprint
    assert S.density < 0.002


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        SparseNDArray.from_coo([0, 5], [0, 0], [1.0, 1.0], (3, 3))  # row out of range
    with pytest.raises(ValueError):
        SparseNDArray.from_coo([0, 1], [0, -1], [1.0, 1.0], (3, 3))  # negative column
    with pytest.raises(ValueError):
        SparseNDArray.from_coo([0, 1], [0], [1.0, 1.0], (3, 3))  # ragged lists
    with pytest.raises(ValueError):
        SparseNDArray.from_dense(np.zeros((2, 2, 2), dtype=np.float32))  # not 2-D
    with pytest.raises(ValueError):
        SparseNDArray([0, 2, 1], [0, 0], [1.0, 1.0], (2, 2))  # indptr not monotone
    with pytest.raises(TypeError):
        SparseTensor(np.eye(3))  # must wrap a SparseNDArray


######################################################################
# 2. Transpose
######################################################################


@pytest.mark.parametrize("m,n,density", _SPARSE_CASES)
@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_transpose(device, m, n, density):
    D = random_sparse(m, n, density)
    S = SparseNDArray.from_dense(D, device=device)
    St = S.transpose()
    assert St.shape == (n, m)
    np.testing.assert_array_equal(St.to_dense().numpy(), D.T)
    # column indices stay sorted inside each row, as the CSR layout promises
    for i in range(n):
        row = St.indices[St.indptr[i] : St.indptr[i + 1]]
        assert np.all(np.diff(row) > 0)
    # cached in both directions
    assert S.T is St and St.T is S


def test_transpose_kernels_agree_across_devices():
    D = random_sparse(30, 17, 0.15, seed=3)
    a = SparseNDArray.from_dense(D, device=nd.cpu()).T
    b = SparseNDArray.from_dense(D, device=nd.cpu_numpy()).T
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.data, b.data)


######################################################################
# 3. SpMM forward
######################################################################


@pytest.mark.parametrize("d", [1, 3, 16])
@pytest.mark.parametrize("m,n,density", _SPARSE_CASES)
@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_spmm_equals_dense_matmul(device, m, n, density, d):
    D = random_sparse(m, n, density)
    X = np.random.default_rng(2).standard_normal((n, d)).astype(np.float32)
    S = SparseNDArray.from_dense(D, device=device)
    out = S.spmm(nd.NDArray(X, device=device))
    assert out.shape == (m, d) and out.device == device
    np.testing.assert_allclose(out.numpy(), D @ X, rtol=1e-5, atol=1e-5)
    # and equals needle's own dense matmul
    dense_out = nd.NDArray(D, device=device) @ nd.NDArray(X, device=device)
    np.testing.assert_allclose(out.numpy(), dense_out.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_spmm_accepts_non_compact_operand(device):
    # a transposed view and a broadcast view share memory with their source,
    # so the kernel must see a compacted copy
    D = random_sparse(6, 4, 0.5)
    S = SparseNDArray.from_dense(D, device=device)
    X = np.random.default_rng(4).standard_normal((3, 4)).astype(np.float32)
    transposed = nd.NDArray(X, device=device).permute((1, 0))
    np.testing.assert_allclose(S.spmm(transposed).numpy(), D @ X.T, rtol=1e-5, atol=1e-5)
    column = np.arange(4, dtype=np.float32).reshape(4, 1)
    broadcast = nd.NDArray(column, device=device).broadcast_to((4, 5))
    np.testing.assert_allclose(
        S.spmm(broadcast).numpy(), D @ np.broadcast_to(column, (4, 5)), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_spmm_rejects_bad_operands(device):
    S = SparseNDArray.from_dense(random_sparse(4, 3, 0.5), device=device)
    with pytest.raises(ValueError):
        S.spmm(nd.NDArray(np.zeros((4, 2), dtype=np.float32), device=device))  # needs 3 rows
    with pytest.raises(ValueError):
        S.spmm(nd.NDArray(np.zeros((3,), dtype=np.float32), device=device))  # needs 2-D
    with pytest.raises(TypeError):
        S.spmm(np.zeros((3, 2), dtype=np.float32))  # needs an NDArray
    other = nd.cpu_numpy() if device == nd.cpu() else nd.cpu()
    with pytest.raises(ValueError):
        S.spmm(nd.NDArray(np.zeros((3, 2), dtype=np.float32), device=other))  # device mismatch


def test_spmm_at_city_scale():
    # 160,000 nodes. The dense adjacency would need 102 GB; CSR needs about 10 MB.
    rows, cols, vals, n = normalized_grid_adjacency(400)
    S = SparseNDArray.from_coo(rows, cols, vals, (n, n), device=nd.cpu())
    assert S.nbytes < 12 * 2**20
    ones = nd.NDArray(np.ones((n, 2), dtype=np.float32), device=nd.cpu())
    # A @ 1 is the vector of row sums, which has a closed form from the COO lists
    expected = np.bincount(rows, weights=vals, minlength=n)
    np.testing.assert_allclose(S.spmm(ones).numpy()[:, 0], expected, rtol=1e-4)


######################################################################
# 4. SpMM autodiff
######################################################################


def numerical_gradient(f, x, eps=1e-2):
    """Central-difference gradient of the scalar f() with respect to Tensor x."""
    base = x.numpy().astype(np.float32)
    grad = np.zeros(base.shape, dtype=np.float64)
    for index in np.ndindex(*base.shape):
        for sign in (+1.0, -1.0):
            shifted = base.copy()
            shifted[index] += sign * eps
            x.cached_data = nd.NDArray(shifted, device=x.device)
            grad[index] += sign * float(f().numpy().sum())
    x.cached_data = nd.NDArray(base, device=x.device)
    return grad / (2 * eps)


@pytest.mark.parametrize("m,n,density", [(8, 8, 0.3), (12, 5, 0.2), (5, 12, 0.2)])
@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_spmm_gradient_matches_numerical(device, m, n, density):
    D = random_sparse(m, n, density)
    A = SparseTensor(SparseNDArray.from_dense(D, device=device))
    rng = np.random.default_rng(5)
    X = ndl.Tensor(rng.standard_normal((n, 3)).astype(np.float32), device=device)
    C = ndl.Tensor(rng.standard_normal((m, 3)).astype(np.float32), device=device, requires_grad=False)

    # quadratic in X, so central differences are exact up to float32 rounding
    def loss():
        Y = spmm(A, X)
        return (Y * Y * C).sum()

    loss().backward()
    np.testing.assert_allclose(X.grad.numpy(), numerical_gradient(loss, X), rtol=2e-2, atol=2e-2)
    # closed form: dL/dX = A^T (2 Y * C)
    Y = D @ X.numpy()
    np.testing.assert_allclose(X.grad.numpy(), D.T @ (2 * Y * C.numpy()), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_two_layer_graph_network_matches_dense_path(device):
    """ReLU(A X W1) -> A H W2 -> loss, once through SpMM and once through dense MatMul.

    The two graphs must give the same loss and the same gradients for both
    weight matrices. This covers gradient flow *through* SpMM into earlier
    layers, and the same sparse matrix used twice in one graph.
    """
    rows, cols, vals, n = normalized_grid_adjacency(5)
    A_sparse = SparseTensor.from_coo(rows, cols, vals, (n, n), device=device)
    A_dense = A_sparse.to_dense()
    rng = np.random.default_rng(6)
    X = ndl.Tensor(rng.standard_normal((n, 4)).astype(np.float32), device=device, requires_grad=False)
    target = ndl.Tensor(rng.standard_normal((n, 2)).astype(np.float32), device=device, requires_grad=False)
    W1_init = rng.standard_normal((4, 8)).astype(np.float32)
    W2_init = rng.standard_normal((8, 2)).astype(np.float32)

    def run(propagate):
        W1 = ndl.Tensor(W1_init, device=device)
        W2 = ndl.Tensor(W2_init, device=device)
        hidden = ndl.relu(propagate(X @ W1))
        error = propagate(hidden @ W2) - target
        loss = (error * error).sum()
        loss.backward()
        return loss.numpy(), W1.grad.numpy(), W2.grad.numpy()

    sparse_result = run(lambda H: spmm(A_sparse, H))
    dense_result = run(lambda H: A_dense @ H)
    for got, expected in zip(sparse_result, dense_result):
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_gradient_accumulates_when_input_is_reused(device):
    D = random_sparse(6, 6, 0.4)
    A = SparseTensor(SparseNDArray.from_dense(D, device=device))
    X = ndl.Tensor(np.random.default_rng(7).standard_normal((6, 2)).astype(np.float32), device=device)
    # X feeds two SpMM nodes: Y = A X + A (A X)
    (spmm(A, X) + spmm(A, spmm(A, X))).sum().backward()
    ones = np.ones((6, 2), dtype=np.float32)
    np.testing.assert_allclose(X.grad.numpy(), D.T @ ones + D.T @ (D.T @ ones), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES, ids=_DEVICE_IDS)
def test_gradient_descent_through_spmm_learns(device):
    """Fit Y = A X W by gradient descent on W; the loss must fall by 100x."""
    rows, cols, vals, n = normalized_grid_adjacency(8)
    A = SparseTensor.from_coo(rows, cols, vals, (n, n), device=device)
    rng = np.random.default_rng(8)
    X = ndl.Tensor(rng.standard_normal((n, 5)).astype(np.float32), device=device, requires_grad=False)
    W_true = rng.standard_normal((5, 1)).astype(np.float32)
    Y = ndl.Tensor(A.array.to_dense().numpy() @ X.numpy() @ W_true, device=device, requires_grad=False)
    W = ndl.Tensor(np.zeros((5, 1), dtype=np.float32), device=device)

    losses = []
    for _ in range(200):
        error = spmm(A, X @ W) - Y
        loss = (error * error).sum() / n
        loss.backward()
        losses.append(float(loss.numpy().sum()))
        W.data = W.data - 0.5 * W.grad.data
    assert losses[-1] < 1e-2 * losses[0]
    np.testing.assert_allclose(W.numpy(), W_true, atol=5e-2)


def test_spmm_is_a_unary_tensor_op():
    # the op is an ordinary unary TensorOp: one graph input, the sparse matrix is a parameter
    A = SparseTensor(SparseNDArray.from_dense(random_sparse(4, 4, 0.5)))
    X = ndl.Tensor(np.ones((4, 2), dtype=np.float32))
    out = spmm(A, X)
    assert isinstance(out, ndl.Tensor)
    assert len(out.inputs) == 1 and out.inputs[0] is X
    assert out.op.A is A
    with pytest.raises(TypeError):
        spmm(A.to_dense(), X)
