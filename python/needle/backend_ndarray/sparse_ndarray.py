"""Sparse matrix storage for needle.

`SparseNDArray` is the sparse counterpart of `NDArray`. It stores a 2-D float32
matrix in compressed sparse row (CSR) form and can multiply itself with a dense
`NDArray` on the same device.

Why CSR. A sparse matrix-times-dense-matrix product (SpMM) reads the sparse
operand one row at a time. CSR keeps the entries of a row next to each other in
memory, so that read is a single linear scan. Coordinate (COO) lists are the
natural format to *build* a matrix from an edge list, so COO is the
construction format and CSR is the storage format.

Layout, for a matrix of shape (m, n) with nnz stored entries:

    indptr   int32, length m + 1    row i owns entries indptr[i] : indptr[i + 1]
    indices  int32, length nnz      column of each entry, ascending within a row
    data     float32, length nnz    value of each entry

Example::

    [[5, 0, 0],          indptr  = [0, 1, 1, 3]
     [0, 0, 0],    ->    indices = [0, 0, 2]
     [7, 0, 9]]          data    = [5, 7, 9]

The three arrays are NumPy buffers. Dense needle arrays live in a float-only
`AlignedArray`, which cannot hold integer indices, so the index arrays stay in
NumPy and the backend kernels (`spmm`, `csr_transpose`) read them directly.
"""

from typing import Optional

import numpy as np

from .ndarray import BackendDevice, NDArray, default_device

INDEX_DTYPE = np.int32
VALUE_DTYPE = np.float32


class SparseNDArray:
    """A 2-D sparse float32 matrix in CSR form, bound to a needle device.

    Instances are immutable: every operation returns a new object or a dense
    `NDArray`. Build one with `from_coo` or `from_dense` rather than calling
    the constructor with raw CSR arrays, unless the arrays are known to be valid.
    """

    def __init__(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        shape: tuple[int, int],
        device: Optional[BackendDevice] = None,
    ) -> None:
        if len(shape) != 2:
            raise ValueError(f"SparseNDArray is 2-D only, got shape {tuple(shape)}")
        self._shape = (int(shape[0]), int(shape[1]))
        self._device = device if device is not None else default_device()
        if not hasattr(self._device, "spmm"):
            raise NotImplementedError(f"device {self._device} has no sparse kernels (CPU only)")

        # Contiguous arrays of the exact dtypes the C++ kernels expect, so the
        # bindings can borrow the buffers instead of converting on every call.
        self.indptr = np.ascontiguousarray(indptr, dtype=INDEX_DTYPE)
        self.indices = np.ascontiguousarray(indices, dtype=INDEX_DTYPE)
        self.data = np.ascontiguousarray(data, dtype=VALUE_DTYPE)
        self._validate()

        self._transpose_cache: Optional["SparseNDArray"] = None

    def _validate(self) -> None:
        """Reject malformed CSR arrays before they reach an unchecked C++ loop."""
        m, n = self._shape
        if self.indptr.shape != (m + 1,):
            raise ValueError(f"indptr must have length {m + 1}, got {self.indptr.shape}")
        if self.indices.shape != self.data.shape or self.indices.ndim != 1:
            raise ValueError("indices and data must be 1-D arrays of equal length")
        if self.indptr[0] != 0 or self.indptr[-1] != len(self.data):
            raise ValueError("indptr must start at 0 and end at nnz")
        if np.any(np.diff(self.indptr) < 0):
            raise ValueError("indptr must be non-decreasing")
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max() >= n):
            raise ValueError(f"column index out of range for {n} columns")

    ### Construction

    @staticmethod
    def from_coo(
        rows,
        cols,
        vals,
        shape: tuple[int, int],
        device: Optional[BackendDevice] = None,
    ) -> "SparseNDArray":
        """Build from coordinate lists: entry k is `vals[k]` at `(rows[k], cols[k])`.

        The entries may come in any order. Repeated coordinates are summed,
        which is what assembling a graph from an edge list with parallel
        edges needs. This is the constructor the data pipeline's `.npz` files
        (keys `rows`, `cols`, `vals`, `n`) are written for.
        """
        m, n = int(shape[0]), int(shape[1])
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        cols = np.asarray(cols, dtype=np.int64).reshape(-1)
        vals = np.asarray(vals, dtype=VALUE_DTYPE).reshape(-1)
        if not (len(rows) == len(cols) == len(vals)):
            raise ValueError("rows, cols and vals must have the same length")
        if len(rows) and (rows.min() < 0 or rows.max() >= m or cols.min() < 0 or cols.max() >= n):
            raise ValueError(f"coordinate out of range for shape {(m, n)}")

        # Sort by row, then by column inside a row (lexsort's last key is primary).
        order = np.lexsort((cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[order]

        # After sorting, duplicates are adjacent: keep the first of each run and
        # sum the run's values into it.
        if len(rows):
            is_first = np.empty(len(rows), dtype=bool)
            is_first[0] = True
            is_first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
            starts = np.flatnonzero(is_first)
            vals = np.add.reduceat(vals, starts).astype(VALUE_DTYPE)
            rows, cols = rows[starts], cols[starts]

        # Row counts, prefix-summed, give where each row starts.
        indptr = np.zeros(m + 1, dtype=INDEX_DTYPE)
        indptr[1:] = np.cumsum(np.bincount(rows, minlength=m))
        return SparseNDArray(indptr, cols, vals, (m, n), device=device)

    @staticmethod
    def from_dense(array, device: Optional[BackendDevice] = None) -> "SparseNDArray":
        """Build from a dense 2-D `NDArray` or NumPy array, keeping the nonzeros."""
        if isinstance(array, NDArray):
            device = device if device is not None else array.device
            array = array.numpy()
        array = np.asarray(array, dtype=VALUE_DTYPE)
        if array.ndim != 2:
            raise ValueError(f"from_dense needs a 2-D array, got {array.ndim}-D")
        rows, cols = np.nonzero(array)
        return SparseNDArray.from_coo(rows, cols, array[rows, cols], array.shape, device=device)

    ### Properties

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def device(self) -> BackendDevice:
        return self._device

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def nnz(self) -> int:
        """Number of stored entries."""
        return int(len(self.data))

    @property
    def density(self) -> float:
        """Stored entries as a fraction of all m * n entries."""
        total = self._shape[0] * self._shape[1]
        return self.nnz / total if total else 0.0

    @property
    def nbytes(self) -> int:
        """Memory held by the three CSR arrays, in bytes."""
        return int(self.indptr.nbytes + self.indices.nbytes + self.data.nbytes)

    def __repr__(self) -> str:
        return (
            f"SparseNDArray(shape={self._shape}, nnz={self.nnz}, "
            f"density={self.density:.2e}, device={self._device})"
        )

    ### Conversion

    def to_coo(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(rows, cols, vals)`, sorted by row and then by column."""
        rows = np.repeat(np.arange(self._shape[0], dtype=INDEX_DTYPE), np.diff(self.indptr))
        return rows, self.indices.copy(), self.data.copy()

    def to_dense(self) -> NDArray:
        """Materialize as a dense `NDArray` on the same device (O(m * n) memory)."""
        dense = np.zeros(self._shape, dtype=VALUE_DTYPE)
        rows, cols, vals = self.to_coo()
        dense[rows, cols] = vals
        return NDArray(dense, device=self._device)

    def to(self, device: BackendDevice) -> "SparseNDArray":
        """Rebind to another device. The CSR arrays are host memory and are shared."""
        if device == self._device:
            return self
        return SparseNDArray(self.indptr, self.indices, self.data, self._shape, device=device)

    ### Linear algebra

    def transpose(self) -> "SparseNDArray":
        """Return the transpose as a new CSR matrix of shape (n, m).

        The backward pass of SpMM multiplies by the transpose on every call, so
        the result is computed once and cached. The cache is safe because
        instances are immutable.
        """
        if self._transpose_cache is None:
            m, n = self._shape
            out_indptr = np.empty(n + 1, dtype=INDEX_DTYPE)
            out_indices = np.empty(self.nnz, dtype=INDEX_DTYPE)
            out_data = np.empty(self.nnz, dtype=VALUE_DTYPE)
            self._device.csr_transpose(
                self.indptr, self.indices, self.data, out_indptr, out_indices, out_data, m, n
            )
            transposed = SparseNDArray(out_indptr, out_indices, out_data, (n, m), device=self._device)
            transposed._transpose_cache = self
            self._transpose_cache = transposed
        return self._transpose_cache

    @property
    def T(self) -> "SparseNDArray":
        return self.transpose()

    def spmm(self, x: NDArray) -> NDArray:
        """Sparse-dense product `self @ x`.

        Args:
            x: dense `NDArray` of shape (n, d) on the same device.

        Returns:
            Dense `NDArray` of shape (m, d). Time is O(nnz * d).
        """
        if not isinstance(x, NDArray):
            raise TypeError(f"spmm expects a dense NDArray, got {type(x).__name__}")
        if x.ndim != 2:
            raise ValueError(f"spmm expects a 2-D dense operand, got shape {x.shape}")
        m, n = self._shape
        if x.shape[0] != n:
            raise ValueError(f"shape mismatch: sparse {self._shape} @ dense {x.shape}")
        if x.device != self._device:
            raise ValueError(f"device mismatch: sparse on {self._device}, dense on {x.device}")

        d = x.shape[1]
        out = NDArray.make((m, d), device=self._device)
        # The kernel indexes x as a flat row-major buffer, so it must be compact.
        self._device.spmm(
            self.indptr, self.indices, self.data, x.compact()._handle, out._handle, m, d
        )
        return out

    def __matmul__(self, other: NDArray) -> NDArray:
        return self.spmm(other)
