from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

from ..backend_selection import array_api, BACKEND 

class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        lse_class = LogSumExp(axes=(1,))
        desired_shape = tuple([(axis if i !=1 else 1) for i, axis in enumerate(Z.shape)])
        return Z - array_api.reshape(lse_class.compute(Z), desired_shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        softmax = exp(node)
        desired_shape = tuple([(axis if i !=1 else 1) for i, axis in enumerate(Z.shape)])
        return out_grad - summation(out_grad, 1).reshape(desired_shape).broadcast_to(Z.shape) * softmax
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        if self.axes is not None:
            axes_as_tuple = (self.axes,) if isinstance(self.axes, int) else self.axes
            desired_shape = tuple([(axis if i not in axes_as_tuple else 1) for i, axis in enumerate(Z.shape)])
        else:
            desired_shape = tuple([1 for axis in Z.shape])
        max_z = Z.max(axis=self.axes, keepdims=True)
        max_z_dropped = Z.max(axis=self.axes, keepdims=False)
        first_term = array_api.log(array_api.sum(array_api.exp(Z - max_z.reshape(desired_shape).broadcast_to(Z.shape)), axis=self.axes))
        return first_term + max_z_dropped
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        if self.axes is not None:
            axes_as_tuple = (self.axes,) if isinstance(self.axes, int) else self.axes
            desired_shape = tuple([(axis if i not in axes_as_tuple else 1) for i, axis in enumerate(Z.shape)])
        else:
            desired_shape = tuple([1 for axis in Z.shape])
        lse = node.reshape(desired_shape).broadcast_to(Z.shape)
        out_grad_reshaped = out_grad.reshape(desired_shape).broadcast_to(Z.shape)
        return out_grad_reshaped * exp(Z - lse)
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)