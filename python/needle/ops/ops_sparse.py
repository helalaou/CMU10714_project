"""Sparse operators: sparse-dense matrix multiplication with automatic differentiation.

The dense `MatMul` op takes both operands as graph nodes. Here the sparse
operand is a constant of the computation (in a graph neural network it is the
normalized adjacency matrix, fixed by the data), so it is held as a parameter
of the op and only the dense operand is a graph input. Two things follow:

* `autograd.py` needs no change. From its point of view `SpMM` is a unary
  `TensorOp`, like `MulScalar` with a matrix in place of the scalar.
* Only one gradient is needed. For `Y = A X` and a scalar loss L,

      dL/dX = A^T (dL/dY)

  which is itself a sparse-dense product, so the backward pass costs the same
  O(nnz * d) as the forward pass and never builds a dense n x n matrix.
"""

from typing import Optional

from ..autograd import NDArray, Tensor, TensorOp
from ..backend_ndarray import SparseNDArray


class SparseTensor:
    """A constant sparse matrix that can take part in a needle computation.

    This is a thin wrapper that plays the role `Tensor` plays for dense data:
    it owns a `SparseNDArray` and offers the operations a model needs. It is
    deliberately not a `Tensor` subclass. `Tensor` assumes dense storage in
    every method (`numpy()`, `shape`-based broadcasting, elementwise ops), and
    inheriting would mean overriding nearly all of them to raise.
    """

    def __init__(self, array: SparseNDArray) -> None:
        if not isinstance(array, SparseNDArray):
            raise TypeError(
                "SparseTensor wraps a SparseNDArray; build one with "
                "SparseNDArray.from_coo or SparseTensor.from_coo"
            )
        self.array = array
        self._transpose_cache: Optional["SparseTensor"] = None

    @staticmethod
    def from_coo(rows, cols, vals, shape, device=None) -> "SparseTensor":
        """Build directly from coordinate lists (see `SparseNDArray.from_coo`)."""
        return SparseTensor(SparseNDArray.from_coo(rows, cols, vals, shape, device=device))

    @property
    def shape(self) -> tuple:
        return self.array.shape

    @property
    def device(self):
        return self.array.device

    @property
    def dtype(self) -> str:
        return self.array.dtype

    @property
    def nnz(self) -> int:
        return self.array.nnz

    @property
    def T(self) -> "SparseTensor":
        """Transpose, cached so that repeated backward passes reuse it."""
        if self._transpose_cache is None:
            transposed = SparseTensor(self.array.transpose())
            transposed._transpose_cache = self
            self._transpose_cache = transposed
        return self._transpose_cache

    def to_dense(self) -> Tensor:
        """Dense constant `Tensor` with the same entries (for tests and small graphs)."""
        return Tensor.make_const(self.array.to_dense())

    def __matmul__(self, x: Tensor) -> Tensor:
        return spmm(self, x)

    def __repr__(self) -> str:
        return f"needle.SparseTensor(shape={self.shape}, nnz={self.nnz}, device={self.device})"


class SpMM(TensorOp):
    """Multiply a fixed sparse matrix A (m x n) with a dense tensor X (n x d)."""

    def __init__(self, A: SparseTensor) -> None:
        self.A = A

    def compute(self, x: NDArray) -> NDArray:
        return self.A.array.spmm(x)

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor:
        # Built from the same op, so the gradient is itself differentiable.
        return spmm(self.A.T, out_grad)


def spmm(A: SparseTensor, X: Tensor) -> Tensor:
    """Return `A @ X` for a sparse `A` of shape [m, n] and a dense `X` of shape [n, d].

    The gradient flows to `X` only. Inputs with more than two dimensions are not
    handled here: the caller loops or reshapes (for example, one call per time step).
    """
    if not isinstance(A, SparseTensor):
        raise TypeError(f"spmm expects a SparseTensor as its first argument, got {type(A).__name__}")
    return SpMM(A)(X)
