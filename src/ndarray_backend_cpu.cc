#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <iostream>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace needle {
namespace cpu {

#define ALIGNMENT 256
#define TILE 8
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);


/**
 * This is a utility structure for maintaining an array aligned to ALIGNMENT boundaries in
 * memory.  This alignment should be at least TILE * ELEM_SIZE, though we make it even larger
 * here by default.
 */
struct AlignedArray {
  AlignedArray(const size_t size) {
    int ret = posix_memalign((void**)&ptr, ALIGNMENT, size * ELEM_SIZE);
    if (ret != 0) throw std::bad_alloc();
    this->size = size;
  }
  ~AlignedArray() { free(ptr); }
  size_t ptr_as_int() {return (size_t)ptr; }
  scalar_t* ptr;
  size_t size;
};



void Fill(AlignedArray* out, scalar_t val) {
  /**
   * Fill the values of an aligned array with val
   */
  for (int i = 0; i < out->size; i++) {
    out->ptr[i] = val;
  }
}

void FuncByIndex(const AlignedArray& a, AlignedArray* out,
    std::function<void(const AlignedArray&, AlignedArray*, int, int)> func, 
    std::vector<int32_t> shape, std::vector<int32_t> strides, size_t offset, size_t max_size) {
  
  // initialize
  std::vector<int32_t> counts(shape.size(), 0);
  int strided_index = offset;

  // fill the array
  for (int compact_index = 0; compact_index < max_size; compact_index++) {  // out_index gets incremented after each loop
    
    func(a, out, strided_index, compact_index);  // call what you want to do
    
    // increment counts
    int d = shape.size() - 1;
    counts[d] = counts[d] + 1;
    while (d > 0 && counts[d] == shape[d]) {
      counts[d] = 0;  // reset
      d = d - 1;  // continue resetting
      counts[d] = counts[d] + 1;  // increment the rest
    }
    
    // compute the next strided_index
    strided_index = offset;
    for (int s = 0; s < strides.size(); s++) {
      strided_index = strided_index + counts[s]*strides[s];
    }
  }
}

// later: templates?
void CompactHelper(const AlignedArray& a, AlignedArray* out, int strided_index, int compact_index) {
  out->ptr[compact_index] = a.ptr[strided_index];  // assign values
}

void Compact(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory
   *
   * Args:
   *   a: non-compact representation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   *
   * Returns:
   *  void (you need to modify out directly, rather than returning anything; this is true for all the
   *  function will implement here, so we won't repeat this note.)
   */
  /// BEGIN SOLUTION
  FuncByIndex(a, out, CompactHelper, shape, strides, offset, out->size);
  /// END SOLUTION
}

void EwiseSetitemHelper(const AlignedArray& a, AlignedArray* out, int strided_index, int compact_index) {
  out->ptr[strided_index] = a.ptr[compact_index];
}

void EwiseSetitem(const AlignedArray& a, AlignedArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array
   *
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  FuncByIndex(a, out, EwiseSetitemHelper, shape, strides, offset, a.size);
  /// END SOLUTION
}

void ScalarSetitem(const size_t size, scalar_t val, AlignedArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   *
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the
   *         product of items in shape, but convenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */

  /// BEGIN SOLUTION
  // later: combine with modular indexing
  // initialize
  std::vector<int32_t> counts(shape.size(), 0);
  int strided_index = offset;

  // fill the array
  for (int compact_index = 0; compact_index < size; compact_index++) {  // out_index gets incremented after each loop
    
    out->ptr[strided_index] = val;
    
    // increment counts
    int d = shape.size() - 1;
    counts[d] = counts[d] + 1;
    while (d > 0 && counts[d] == shape[d]) {
      counts[d] = 0;  // reset
      d = d - 1;  // continue resetting
      counts[d] = counts[d] + 1;  // increment the rest
    }
    
    // compute the next strided_index
    strided_index = offset;
    for (int s = 0; s < strides.size(); s++) {
      strided_index = strided_index + counts[s]*strides[s];
    }
  }
  /// END SOLUTION
}

void EwiseAdd(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  /**
   * Set entries in out to be the sum of correspondings entires in a and b.
   */
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] + b.ptr[i];
  }
}

void ScalarAdd(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  /**
   * Set entries in out to be the sum of corresponding entry in a plus the scalar val.
   */
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] + val;
  }
}


/**
 * In the code the follows, use the above template to create analogous element-wise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */

void EwiseMul(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] * b.ptr[i];
  }
}

void ScalarMul(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] * val;
  }
}

void EwiseDiv(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] / b.ptr[i];
  }
}

void ScalarDiv(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = a.ptr[i] / val;
  }
}

void ScalarPower(const AlignedArray& a, scalar_t val, AlignedArray* out) {  // TODO: fix
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = std::pow(a.ptr[i], val);
  }
}

void EwiseMaximum(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    if (a.ptr[i] >= b.ptr[i]) {
      out->ptr[i] = a.ptr[i];
    } else {
      out->ptr[i] = b.ptr[i];
    }
  }
}

void ScalarMaximum(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    if (a.ptr[i] >= val) {
      out->ptr[i] = a.ptr[i];
    } else {
      out->ptr[i] = val;
    }
  }
}

void EwiseEq(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = (a.ptr[i] == b.ptr[i]);
  }
}

void ScalarEq(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = (a.ptr[i] == val);
  }
}

void EwiseGe(const AlignedArray& a, const AlignedArray& b, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = (a.ptr[i] >= b.ptr[i]);
  }
}

void ScalarGe(const AlignedArray& a, scalar_t val, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = (a.ptr[i] >= val);
  }
}

void EwiseLog(const AlignedArray& a, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = std::log(a.ptr[i]);
  }
}

void EwiseExp(const AlignedArray& a, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = std::exp(a.ptr[i]);
  }
}

void EwiseTanh(const AlignedArray& a, AlignedArray* out) {
  for (size_t i = 0; i < a.size; i++) {
    out->ptr[i] = std::tanh(a.ptr[i]);
  }
}
// end of that set of naive implementations

void Matmul(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m, uint32_t n,
            uint32_t p) {
  /**
   * Multiply two (compact) matrices into an output (also compact) matrix.  For this implementation
   * you can use the "naive" three-loop algorithm.
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: compact 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   m: rows of a / out
   *   n: columns of a / rows of b
   *   p: columns of b / out
   */

  /// BEGIN SOLUTION
  // (see slide 10 of https://dlsyscourse.org/slides/11-hardware-acceleration.pdf)
  for (uint32_t a_row = 0; a_row < m; a_row++) {
    for (uint32_t b_col = 0; b_col < p; b_col++) {
      out->ptr[(a_row * p) + b_col] = 0;
      for (uint32_t k = 0; k < n; k++) {
        out->ptr[(a_row * p) + b_col] += a.ptr[(a_row * n) + k] * b.ptr[(k * p) + b_col];
      }
    }
  }
  /// END SOLUTION
}

inline void AlignedDot(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ out) {

  /**
   * Multiply together two TILE x TILE matrices, and _add _the result to out (it is important to add
   * the result to the existing out, which you should not set to zero beforehand).  We are including
   * the compiler flags here that enable the compile to properly use vector operators to implement
   * this function.  Specifically, the __restrict__ keyword indicates to the compile that a, b, and
   * out don't have any overlapping memory (which is necessary in order for vector operations to be
   * equivalent to their non-vectorized counterparts (imagine what could happen otherwise if a, b,
   * and out had overlapping memory).  Similarly the __builtin_assume_aligned keyword tells the
   * compiler that the input array will be aligned to the appropriate blocks in memory, which also
   * helps the compiler vectorize the code.
   *
   * Args:
   *   a: compact 2D array of size TILE x TILE
   *   b: compact 2D array of size TILE x TILE
   *   out: compact 2D array of size TILE x TILE to write to
   */

  a = (const float*)__builtin_assume_aligned(a, TILE * ELEM_SIZE);
  b = (const float*)__builtin_assume_aligned(b, TILE * ELEM_SIZE);
  out = (float*)__builtin_assume_aligned(out, TILE * ELEM_SIZE);

  /// BEGIN SOLUTION
  for (int a_row = 0; a_row < TILE; a_row++) {
    for (int b_col = 0; b_col < TILE; b_col++) {
      for (int k = 0; k < TILE; k++) {
        out[(a_row * TILE) + b_col] += a[(a_row * TILE) + k] * b[(k * TILE) + b_col];
      }
    }
  }
  /// END SOLUTION
}

void MatmulTiled(const AlignedArray& a, const AlignedArray& b, AlignedArray* out, uint32_t m,
                 uint32_t n, uint32_t p) {
  /**
   * Matrix multiplication on tiled representations of array.  In this setting, a, b, and out
   * are all *4D* compact arrays of the appropriate size, e.g. a is an array of size
   *   a[m/TILE][n/TILE][TILE][TILE]
   * You should do the multiplication tile-by-tile to improve performance of the array (i.e., this
   * function should call `AlignedDot()` implemented above).
   *
   * Note that this function will only be called when m, n, p are all multiples of TILE, so you can
   * assume that this division happens without any remainder.
   *
   * Args:
   *   a: compact 4D array of size m/TILE x n/TILE x TILE x TILE
   *   b: compact 4D array of size n/TILE x p/TILE x TILE x TILE
   *   out: compact 4D array of size m/TILE x p/TILE x TILE x TILE to write to
   *   m: rows of a / out
   *   n: columns of a / rows of b
   *   p: columns of b / out
   *
   */
  /// BEGIN SOLUTION
  Fill(out, 0);
  for (uint32_t a_row = 0; a_row < m/TILE; a_row++) {
    for (uint32_t b_col = 0; b_col < p/TILE; b_col++) {
      for (uint32_t k = 0; k < n/TILE; k++) {
        AlignedDot(&a.ptr[((a_row * (n/TILE)) + k) * TILE * TILE], &b.ptr[((k * (p/TILE)) + b_col) * TILE * TILE], &out->ptr[((a_row * (p/TILE)) + b_col) * TILE * TILE]);
      }
    }
  }
  /// END SOLUTION
}

void ReduceMax(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   reduce_size: size of the dimension to reduce over
   */

  /// BEGIN SOLUTION
  size_t a_index = 0;
  for (int i = 0; i < out->size; i++) {  // each group
    scalar_t max_of_block = a.ptr[a_index];
    for (int j = 0; j < reduce_size; j++) {
      if (a.ptr[a_index] > max_of_block) {
        max_of_block = a.ptr[a_index];
      }
      a_index++;
    }
    out->ptr[i] = max_of_block;
  }
  /// END SOLUTION
}

void ReduceSum(const AlignedArray& a, AlignedArray* out, size_t reduce_size) {
  /**
   * Reduce by taking sum over `reduce_size` contiguous blocks.
   *
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   reduce_size: size of the dimension to reduce over
   */

  /// BEGIN SOLUTION
  size_t a_index = 0;
  for (int i = 0; i < out->size; i++) {  // each group
    scalar_t running_sum = 0;
    for (int j = 0; j < reduce_size; j++) {
      running_sum = running_sum + a.ptr[a_index];
      out->ptr[i] = running_sum;
      a_index++;
    }
    out->ptr[i] = running_sum;
  }
  /// END SOLUTION
}


/**
 * ---------------------------------------------------------------------------------------------
 * Sparse kernels (final project).
 *
 * A sparse matrix A of shape m x n is stored in compressed sparse row (CSR) form:
 *   - indptr  (int32, length m + 1): row i owns the entries indptr[i] .. indptr[i + 1] - 1
 *   - indices (int32, length nnz):   column of each stored entry, ascending within a row
 *   - data    (float32, length nnz): value of each stored entry
 * The index arrays are integers, so they cannot live in an AlignedArray (which only holds
 * scalar_t). They stay in NumPy buffers owned by the Python SparseNDArray object, and the
 * bindings below read them without copying.
 * ---------------------------------------------------------------------------------------------
 */

void SpMMKernel(const int32_t* __restrict__ indptr, const int32_t* __restrict__ indices,
                const scalar_t* __restrict__ data, const scalar_t* __restrict__ x,
                scalar_t* __restrict__ out, size_t m, size_t d) {
  /**
   * Sparse-dense matrix product: out = A * X.
   *
   * Args:
   *   indptr, indices, data: CSR representation of A (m x n)
   *   x: compact dense n x d matrix
   *   out: compact dense m x d matrix to write to
   *   m: rows of A / out
   *   d: columns of x / out
   *
   * Cost is O(nnz * d) time and no extra memory, against O(m * n * d) for the dense product.
   * Each stored entry A[i, c] adds a scaled copy of row c of X to row i of the output. Both
   * rows are contiguous runs of d floats, so the inner loop vectorizes.
   */
  for (size_t i = 0; i < m; i++) {
    scalar_t* out_row = out + i * d;
    for (size_t j = 0; j < d; j++) out_row[j] = 0;
    for (int32_t k = indptr[i]; k < indptr[i + 1]; k++) {
      const scalar_t a_ic = data[k];
      const scalar_t* x_row = x + (size_t)indices[k] * d;
      for (size_t j = 0; j < d; j++) {
        out_row[j] += a_ic * x_row[j];
      }
    }
  }
}

void CSRTransposeKernel(const int32_t* indptr, const int32_t* indices, const scalar_t* data,
                        int32_t* out_indptr, int32_t* out_indices, scalar_t* out_data,
                        size_t m, size_t n) {
  /**
   * Transpose a CSR matrix: (indptr, indices, data) of shape m x n becomes
   * (out_indptr, out_indices, out_data) of shape n x m.
   *
   * This is a counting sort on the column index, O(nnz + m + n). Rows are visited in ascending
   * order, so the row indices inside every output row come out sorted as well.
   *
   * Args:
   *   out_indptr: length n + 1
   *   out_indices, out_data: length nnz
   */
  const size_t nnz = (size_t)indptr[m];

  // 1. count the entries in each column; out_indptr[c + 1] holds the count of column c
  for (size_t c = 0; c <= n; c++) out_indptr[c] = 0;
  for (size_t k = 0; k < nnz; k++) out_indptr[indices[k] + 1]++;

  // 2. prefix sum turns the counts into the start offset of each output row
  for (size_t c = 0; c < n; c++) out_indptr[c + 1] += out_indptr[c];

  // 3. scatter every entry to the next free slot of its column
  std::vector<int32_t> next(out_indptr, out_indptr + n);
  for (size_t i = 0; i < m; i++) {
    for (int32_t k = indptr[i]; k < indptr[i + 1]; k++) {
      const int32_t dest = next[indices[k]]++;
      out_indices[dest] = (int32_t)i;
      out_data[dest] = data[k];
    }
  }
}

}  // namespace cpu
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cpu, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cpu;

  m.attr("__device_name__") = "cpu";
  m.attr("__tile_size__") = TILE;

  py::class_<AlignedArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def("ptr", &AlignedArray::ptr_as_int)
      .def_readonly("size", &AlignedArray::size);

  // return numpy array (with copying for simplicity, otherwise garbage
  // collection is a pain)
  m.def("to_numpy", [](const AlignedArray& a, std::vector<size_t> shape,
                       std::vector<size_t> strides, size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });
    return py::array_t<scalar_t>(shape, numpy_strides, a.ptr + offset);
  });

  // convert from numpy (with copying)
  m.def("from_numpy", [](py::array_t<scalar_t> a, AlignedArray* out) {
    std::memcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE);
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  m.def("ewise_mul", EwiseMul);
  m.def("scalar_mul", ScalarMul);
  m.def("ewise_div", EwiseDiv);
  m.def("scalar_div", ScalarDiv);
  m.def("scalar_power", ScalarPower);

  m.def("ewise_maximum", EwiseMaximum);
  m.def("scalar_maximum", ScalarMaximum);
  m.def("ewise_eq", EwiseEq);
  m.def("scalar_eq", ScalarEq);
  m.def("ewise_ge", EwiseGe);
  m.def("scalar_ge", ScalarGe);

  m.def("ewise_log", EwiseLog);
  m.def("ewise_exp", EwiseExp);
  m.def("ewise_tanh", EwiseTanh);

  m.def("matmul", Matmul);
  m.def("matmul_tiled", MatmulTiled);

  m.def("reduce_max", ReduceMax);
  m.def("reduce_sum", ReduceSum);

  // ---- sparse kernels (final project) ----
  // The CSR arrays arrive as NumPy buffers. c_style | forcecast guarantees a contiguous
  // buffer of the right dtype; SparseNDArray already stores them that way, so no copy happens.
  typedef py::array_t<int32_t, py::array::c_style | py::array::forcecast> IndexArray;
  typedef py::array_t<scalar_t, py::array::c_style | py::array::forcecast> ValueArray;

  m.def("spmm", [](IndexArray indptr, IndexArray indices, ValueArray data, const AlignedArray& x,
                   AlignedArray* out, size_t m, size_t d) {
    if ((size_t)indptr.size() != m + 1) throw std::invalid_argument("spmm: indptr must have m + 1 entries");
    if (indices.size() != data.size()) throw std::invalid_argument("spmm: indices and data differ in length");
    if (out->size != m * d) throw std::invalid_argument("spmm: output must hold m * d entries");
    if (d != 0 && x.size % d != 0) throw std::invalid_argument("spmm: x is not an n x d matrix");
    SpMMKernel(indptr.data(), indices.data(), data.data(), x.ptr, out->ptr, m, d);
  });

  m.def("csr_transpose", [](IndexArray indptr, IndexArray indices, ValueArray data,
                            py::array_t<int32_t> out_indptr, py::array_t<int32_t> out_indices,
                            py::array_t<scalar_t> out_data, size_t m, size_t n) {
    if ((size_t)indptr.size() != m + 1) throw std::invalid_argument("csr_transpose: indptr must have m + 1 entries");
    if ((size_t)out_indptr.size() != n + 1) throw std::invalid_argument("csr_transpose: out_indptr must have n + 1 entries");
    if (out_indices.size() != indices.size() || out_data.size() != data.size())
      throw std::invalid_argument("csr_transpose: output arrays must have nnz entries");
    CSRTransposeKernel(indptr.data(), indices.data(), data.data(), out_indptr.mutable_data(),
                       out_indices.mutable_data(), out_data.mutable_data(), m, n);
  });
}
