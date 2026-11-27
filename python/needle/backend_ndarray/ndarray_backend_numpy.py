import numpy as np


__device_name__ = "numpy"
_datatype = np.float32
_datetype_size = np.dtype(_datatype).itemsize


class Array:
    def __init__(self, size):
        self.array = np.empty(size, dtype=np.float32)

    @property
    def size(self):
        return self.array.size


def to_numpy(a, shape, strides, offset):
    return np.lib.stride_tricks.as_strided(
        a.array[offset:], shape, tuple([s * _datetype_size for s in strides])
    )


def from_numpy(a, out):
    out.array[:] = a.flatten()


def fill(out, val):
    out.array.fill(val)


def compact(a, out, shape, strides, offset):
    out.array[:] = to_numpy(a, shape, strides, offset).flatten()


def ewise_setitem(a, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = a.array.reshape(shape)


def scalar_setitem(size, val, out, shape, strides, offset):
    to_numpy(out, shape, strides, offset)[:] = val


def ewise_add(a, b, out):
    out.array[:] = a.array + b.array


def scalar_add(a, val, out):
    out.array[:] = a.array + val


def ewise_mul(a, b, out):
    out.array[:] = a.array * b.array


def scalar_mul(a, val, out):
    out.array[:] = a.array * val


def ewise_div(a, b, out):
    out.array[:] = a.array / b.array


def scalar_div(a, val, out):
    out.array[:] = a.array / val


def scalar_power(a, val, out):
    out.array[:] = a.array**val


def ewise_maximum(a, b, out):
    out.array[:] = np.maximum(a.array, b.array)


def scalar_maximum(a, val, out):
    out.array[:] = np.maximum(a.array, val)


def ewise_eq(a, b, out):
    out.array[:] = (a.array == b.array).astype(np.float32)


def scalar_eq(a, val, out):
    out.array[:] = (a.array == val).astype(np.float32)


def ewise_ge(a, b, out):
    out.array[:] = (a.array >= b.array).astype(np.float32)


def scalar_ge(a, val, out):
    out.array[:] = (a.array >= val).astype(np.float32)


def ewise_log(a, out):
    out.array[:] = np.log(a.array)


def ewise_exp(a, out):
    out.array[:] = np.exp(a.array)


def ewise_tanh(a, out):
    out.array[:] = np.tanh(a.array)


def matmul(a, b, out, m, n, p):
    out.array[:] = (a.array.reshape(m, n) @ b.array.reshape(n, p)).reshape(-1)


def reduce_max(a, out, reduce_size):
    out.array[:] = a.array[:].reshape(-1, reduce_size).max(axis=1)


def reduce_sum(a, out, reduce_size):
    out.array[:] = a.array[:].reshape(-1, reduce_size).sum(axis=1)


### Sparse kernels (final project). Reference implementations of the C++ kernels in
### src/ndarray_backend_cpu.cc, with identical signatures, so that SparseNDArray works
### on either device and the two can be tested against each other.


def spmm(indptr, indices, data, x, out, m, d):
    """out = A @ X for a CSR matrix A (m x n) and a compact dense X (n x d)."""
    dense = x.array.reshape(-1, d)
    result = np.zeros((m, d), dtype=_datatype)
    if len(data) > 0:
        # one scaled row of X per stored entry, then a segmented sum per row of A
        scaled = data[:, None] * dense[indices]
        starts = indptr[:-1]
        nonempty = starts < indptr[1:]
        # reduceat misreads empty segments, so only non-empty rows are reduced
        result[nonempty] = np.add.reduceat(scaled, starts[nonempty], axis=0)
    out.array[:] = result.reshape(-1)


def csr_transpose(indptr, indices, data, out_indptr, out_indices, out_data, m, n):
    """Transpose an m x n CSR matrix into the preallocated n x m CSR output arrays."""
    rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(indptr))
    # a stable sort on the column keeps rows ascending inside each output row
    order = np.argsort(indices, kind="stable")
    out_indices[:] = rows[order]
    out_data[:] = data[order]
    out_indptr[0] = 0
    out_indptr[1:] = np.cumsum(np.bincount(indices, minlength=n))
