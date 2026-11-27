"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

from ..backend_selection import array_api, BACKEND
from .ops_tuple import *


class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        lhs, rhs = node.inputs
        return rhs * power(lhs, (rhs - 1)) * out_grad, power(lhs, rhs) * log(lhs) * out_grad
        ### END YOUR SOLUTION


def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return self.scalar * (node.inputs[0] ** (self.scalar - 1)) * out_grad
        ### END YOUR SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a / b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        lhs, rhs = node.inputs
        return divide(out_grad, rhs), (-1) * out_grad * divide(lhs, (rhs ** 2))
        ### END YOUR SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a / self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad / self.scalar
        ### END YOUR SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.permute(self.get_perm(len(a.shape)))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # swapping the same two axes again undoes the forward transpose
        return transpose(out_grad, self.axes)
        ### END YOUR SOLUTION

    def get_perm(self, ndim):
        """The axis permutation this op applies to an input of rank ndim."""
        if ndim <= 1:
            return list(range(ndim))
        if self.axes is not None and len(self.axes) == ndim:  # assumes valid input
            return list(self.axes)
        perm = list(range(ndim))
        i, j = self.axes if (self.axes is not None and len(self.axes) == 2) else (-2, -1)
        perm[i], perm[j] = perm[j], perm[i]
        return perm


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.reshape(a, self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return reshape(out_grad, node.inputs[0].shape)
        ### END YOUR SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.broadcast_to(a, self.shape)  # TODO: does a ndl implementation exist?
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return gradient_from_broadcasted(node.inputs[0], out_grad)
        ### END YOUR SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if self.axes is None:
            return a.sum(axis=None, keepdims=False).reshape(())
        else:
            # make axes into tuple, then normalize
            if type(self.axes) == tuple:
                axes_as_tuple = self.axes
            else:
                axes_as_tuple = (self.axes,)
            normalized_axes = tuple([axis if axis >= 0 else axis + len(a.shape) for axis in axes_as_tuple])

            if len(normalized_axes) == 0:
                return a.sum(axis=None, keepdims=False)
            else:
                current_sum = a
                for current_axis in normalized_axes:
                    current_sum = current_sum.sum(axis=current_axis, keepdims=True)
                
                new_shape_as_list = []
                for i, axis_length in enumerate(a.shape):
                    if i not in normalized_axes:
                        new_shape_as_list.append(axis_length)
                
                return current_sum.reshape(tuple(new_shape_as_list))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        if self.axes is not None:
            num_dims = len(node.inputs[0].shape)
            axes_as_tuple = (self.axes,) if isinstance(self.axes, int) else self.axes
            normalized_axes = [axis if axis >= 0 else axis + num_dims for axis in axes_as_tuple]
            desired_axes = tuple([(size if i not in normalized_axes else 1) for i, size in enumerate((node.inputs[0]).shape)])
        else:
            desired_axes = tuple([1 for i in range(len((node.inputs[0]).shape))])
        add_back_axes = reshape(out_grad, desired_axes)
        return broadcast_to(add_back_axes, (node.inputs[0]).shape)
        ### END YOUR SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a @ b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        lhs, rhs = node.inputs
        return gradient_from_broadcasted(lhs, out_grad @ transpose(rhs), rhs, transpose(lhs) @ out_grad)
        ### END YOUR SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return -a
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return -out_grad
        ### END YOUR SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.log(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * (node.inputs[0] ** (-1))
        ### END YOUR SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.exp(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * exp(node.inputs[0])
        ### END YOUR SOLUTION


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.maximum(a, 0)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        mask = Tensor(node.realize_cached_data() > 0, device=out_grad.device, dtype=out_grad.dtype)
        return out_grad * mask
        ### END YOUR SOLUTION


def relu(a):
    return ReLU()(a)


class Tanh(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.tanh(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * (init.ones(*node.shape, device=node.device) - power_scalar(tanh(node.inputs[0]), 2))
        ### END YOUR SOLUTION


def tanh(a):
    return Tanh()(a)


class Stack(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along a new dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        if args is None:
            raise ValueError("args must not be None.")
        if (len(args) > 0):
            same_shape = args[0].shape
            for current in args:
                if current.shape != same_shape:
                    raise ValueError("All arrays need to be of the same size.")
            
            # calculate total and per-arg sizes for the result array
            result_shape_as_list = [dim_len for dim_len in same_shape[0:self.axis]]
            slice_shape_as_list = result_shape_as_list.copy()
            result_shape_as_list.append(len(args))  # create the new dimension where specified
            slice_shape_as_list.append(1)
            result_shape_as_list = result_shape_as_list + [dim_len for dim_len in same_shape[self.axis:]]
            slice_shape_as_list = slice_shape_as_list + [dim_len for dim_len in same_shape[self.axis:]]

            # get a new array to hold the concatenation
            result_shape = tuple(result_shape_as_list)
            slice_shape = tuple(slice_shape_as_list)
            result = array_api.empty(shape=result_shape, device=args[0].device)
            
            i = 0
            while i < len(args):
                # reshape each array before inserting to add dimension of len 1 at axis
                current_reshaped = array_api.reshape(args[i], slice_shape)
                location_in_result_as_list = [slice(None)] * len(result_shape)
                location_in_result_as_list[self.axis] = i
                location_in_result = tuple(location_in_result_as_list)
                result[location_in_result] = current_reshaped
                i += 1
            return result
        else:
            return array_api.empty(shape=())  # this differs from the numpy implementation, which treats a single array as a sequence
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return split(out_grad, self.axis)
        ### END YOUR SOLUTION


def stack(args, axis):
    return Stack(axis)(make_tuple(*args))


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        """
        Splits a tensor along an axis into a tuple of tensors.
        (The "inverse" of Stack)
        Parameters:
        axis - dimension to split
        """
        self.axis = axis

    def compute(self, A):
        ### BEGIN YOUR SOLUTION
        if A is None:
            raise ValueError("The input Tensor must not be None.")
        num_slices = A.shape[self.axis]
        slice_target_shape_as_list = list(A.shape)
        slice_target_shape_as_list.pop(self.axis)
        slice_target_shape = tuple(slice_target_shape_as_list)
        slice_template = [slice(None)] * len(A.shape)
        slices_raw = [A[tuple(slice_template[:self.axis] + [i] + slice_template[(self.axis + 1):])] for i in range(num_slices)]
        slices = []
        for raw in slices_raw:
            current_raw = raw.compact()
            current_raw = array_api.reshape(current_raw, slice_target_shape)
            slices.append(current_raw)
        return slices
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return stack(out_grad, self.axis)
        ### END YOUR SOLUTION


def split(a, axis):
    return Split(axis)(a)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if a is None:
            raise ValueError("The input Tensor must not be None.")
        return array_api.flip(a, self.axes)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return flip(out_grad, self.axes)
        ### END YOUR SOLUTION


def flip(a, axes):
    return Flip(axes)(a)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if a is None:
            raise ValueError("The input Tensor must not be None.")
        new_shape_as_list = []
        for i in range(len(a.shape)):
            new_shape_as_list.append((a.shape[i] * (self.dilation + 1)) if i in self.axes else a.shape[i])
        dilated_array = a.device.full(tuple(new_shape_as_list), 0, dtype=a.dtype)
        slices_to_set = [(
            slice(0, a.shape[axis] * (self.dilation + 1), (self.dilation + 1)) if axis in self.axes
            else slice(0, a.shape[axis], 1)
        ) for axis in range(len(a.shape))]
        dilated_array[tuple(slices_to_set)] = a  # set the items with original data
        return dilated_array.compact()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return undilate(out_grad, self.axes, self.dilation)
        ### END YOUR SOLUTION


def dilate(a, axes, dilation):
    return Dilate(axes, dilation)(a)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if a is None:
            raise ValueError("The input Tensor must not be None.")
        slices_to_get = [(
            slice(0, a.shape[axis], self.dilation + 1) if axis in self.axes
            else slice(0, a.shape[axis], 1)
        ) for axis in range(len(a.shape))]
        return a[tuple(slices_to_get)].compact()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return dilate(out_grad, self.axes, self.dilation)
        ### END YOUR SOLUTION


def undilate(a, axes, dilation):
    return UnDilate(axes, dilation)(a)


class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        ### BEGIN YOUR SOLUTION
        # Pad Z before convolution
        Z_original = A.pad(((0, 0), (self.padding, self.padding), 
            (self.padding, self.padding), (0, 0)))

        # Get dimensions
        N, H, W, C_in = Z_original.shape
        Ns, Hs, Ws, Cs = Z_original.strides
        K, K, C_in, C_out = B.shape

        # Build a 6D view of Z (compacted)
        windows_h = (H-K+1) // self.stride
        windows_w = (W-K+1) // self.stride
        shape_6D = (N, windows_h, windows_w, K, K, C_in)
        strides_6D = (Ns, Hs * self.stride, Ws * self.stride, Hs, Ws, Cs)  # apply stride to output
        Z_6D = Z_original.as_strided(shape_6D, strides_6D).compact()

        # Flatten Z and weight to 2D
        Z_2D = Z_6D.reshape((N*windows_h*windows_w, K*K*C_in))
        weight_2D = B.compact().reshape((K*K*C_in, C_out)).compact()

        # Matmul, then reshape
        result = Z_2D.__matmul__(weight_2D).reshape((N, windows_h, windows_w, C_out)).compact()
        return result
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # permute (which can be done with multiple calls to transpose), transpose, padding
        # X.grad = ...conv(...out_grad, ...W)
            #- W should be flipped over both the kernel dimensions
            # if conv is strided, increase out_grad size with a corresponding dilation
            # padding depends on kernel size and self.padding
        # W.grad = ...conv(...X, ...out_grad)
            # gradients of W must be accumulated over the batches
                # conv can do this accumulation by turning batches into channels via transpose/permute
        # transpose of a conv can be found by flipping the kernel (vertically and horizontally)

        X = node.inputs[0]
        W = node.inputs[1]
        dilated_out_grad = dilate(out_grad, (1, 2), self.stride - 1)
        X_grad = conv(dilated_out_grad, 
                      transpose(flip(W, axes=(0, 1)), axes=(2, 3)), 
                      1, 
                      (W.shape[0] - 1 - self.padding))
        W_grad = transpose(transpose(conv(transpose(X, axes=(0, 3)), 
                                        transpose(dilated_out_grad, axes=(0, 2)).transpose(axes=(0, 1)), 
                                        1, 
                                        self.padding), 
                                    axes=(0, 2)), axes=(0, 1))

        return (X_grad, W_grad)
        ### END YOUR SOLUTION


def conv(a, b, stride=1, padding=1):
    return Conv(stride, padding)(a, b)



# helpers
def gradient_from_broadcasted(input_left, elem_partial_left, input_right=None, elem_partial_right=None):
    all_broadcast_axes_left, _ = get_broadcast_axes(input_left.shape, elem_partial_left.shape)
    sum_left = summation(elem_partial_left, all_broadcast_axes_left) if all_broadcast_axes_left != () else elem_partial_left
    final_left = sum_left.reshape(input_left.shape)

    if input_right is not None and elem_partial_right is not None:
        all_broadcast_axes_right, _ = get_broadcast_axes(input_right.shape, elem_partial_right.shape)
        sum_right = summation(elem_partial_right, all_broadcast_axes_right) if all_broadcast_axes_right != () else elem_partial_right
        final_right = sum_right.reshape(input_right.shape)
        return final_left, final_right
    else:
        return final_left

def get_broadcast_axes(shape1, shape2):
    """Returns the axes along which array1 and array2 were broadcasted.
    Credit: Gemini 2.5 Flash
    """
    # Determine the final target shape
    # target_shape = array_api.broadcast_shapes(shape1, shape2)  # TODO: implement
    target_shape = shape2
    ndim = len(target_shape)
    
    # Broadcast type 1: rank expansion (then stretching):
    ## Pre-pad shapes with 1s on the left to match the target dimensions
    padded1 = (1,) * (ndim - len(shape1)) + shape1
    padded2 = (1,) * (ndim - len(shape2)) + shape2

    # Broadcast type 2: stretching (a dimension of 1 was expanded to a larger size)
    axes1 = []
    axes2 = []
    for axis, (dim1, dim2, tgt) in enumerate(zip(padded1, padded2, target_shape)):
        if dim1 == 1 and tgt > 1:
            axes1.append(axis)
        if dim2 == 1 and tgt > 1:
            axes2.append(axis)

    return tuple(axes1), tuple(axes2)