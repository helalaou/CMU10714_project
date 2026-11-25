"""The module.
"""
from typing import Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""


def _unpack_params(value: object) -> list[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> list["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> list["Module"]:
        return _child_modules(self.__dict__)

    def eval(self) -> None:
        self.training = False
        for m in self._children():
            m.training = False

    def train(self) -> None:
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.kaiming_uniform(fan_in=self.in_features, fan_out=self.out_features, device=device, dtype=dtype))
        self.bias = Parameter(init.kaiming_uniform(fan_in=self.out_features, fan_out=1, device=device, dtype=dtype).reshape((self.out_features,))) if bias \
            else None
        ### END YOUR SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        out = X.matmul(self.weight)
        if self.bias is not None:
            out = out + self.bias.reshape((1, self.out_features)).broadcast_to(out.shape)
        return out
        ### END YOUR SOLUTION


class Flatten(Module):
    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_dim, *others = X.shape
        desired_flat_dim = 1
        for num in others:
            desired_flat_dim *= num
        return X.reshape((batch_dim, desired_flat_dim))
        ### END YOUR SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return ops.relu(x)
        ### END YOUR SOLUTION

class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        i = 0
        result = x
        while i < len(self.modules):
            current_module: Module = self.modules[i]
            result = current_module(result)
            i += 1
        return result
        ### END YOUR SOLUTION


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_size, num_classes = logits.shape
        z_i_term = ops.logsumexp(logits, axes=(1,))
        z_y_term = ops.summation(ops.multiply(logits, init.one_hot(num_classes, y, device=y.device, dtype=y.dtype)), axes=(1,))
        return ops.divide_scalar(ops.summation(z_i_term - z_y_term), batch_size)
        ### END YOUR SOLUTION


class BatchNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        broadcast_weight = self.weight.reshape((1, *(self.weight.shape))).broadcast_to(x.shape)
        broadcast_bias = self.bias.reshape((1, *(self.bias.shape))).broadcast_to(x.shape)
        batch_size = x.shape[0]

        if self.training is True:
            # calculate mean
            observed_mean_raw = ops.divide_scalar(ops.summation(x, (0,)), batch_size)
            observed_mean = observed_mean_raw.reshape((1, self.dim)).broadcast_to(x.shape)
            running_mean_raw = (1 - self.momentum) * self.running_mean + self.momentum * observed_mean_raw
            # normalization_running_mean = running_mean_raw.reshape((1, self.dim)).broadcast_to(x.shape)
            self.running_mean.data = running_mean_raw
            
            # calculate variance
            centered = x - observed_mean
            observed_var_raw = ops.divide_scalar(ops.summation(ops.power_scalar(centered, 2), (0,)), batch_size)
            observed_var = observed_var_raw.reshape((1, self.dim)).broadcast_to(x.shape)
            running_var_raw = (1 - self.momentum) * self.running_var + self.momentum * observed_var_raw
            # normalization_running_var = running_var_raw.reshape((1, self.dim)).broadcast_to(x.shape)
            self.running_var.data = running_var_raw

            fraction_term = ops.divide(centered, ops.power_scalar(ops.add_scalar(observed_var, self.eps), 1/2))
            return ops.add(ops.multiply(broadcast_weight, fraction_term), broadcast_bias)
        else:
            fraction_term = ops.divide(x - self.running_mean.reshape((1, self.dim)).broadcast_to(x.shape), 
                                       ops.power_scalar(ops.add_scalar(self.running_var.reshape((1, self.dim)).broadcast_to(x.shape), self.eps), 1/2))
            return ops.add(ops.multiply(broadcast_weight, fraction_term), broadcast_bias)
        ### END YOUR SOLUTION

class BatchNorm2d(BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor):
        # nchw -> nhcw -> nhwc
        s = x.shape
        _x = x.transpose((1, 2)).transpose((2, 3)).reshape((s[0] * s[2] * s[3], s[1]))
        y = super().forward(_x).reshape((s[0], s[2], s[3], s[1]))
        return y.transpose((2,3)).transpose((1,2))


class LayerNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        broadcast_weight = self.weight.reshape((1, *(self.weight.shape))).broadcast_to(x.shape)
        broadcast_bias = self.bias.reshape((1, *(self.bias.shape))).broadcast_to(x.shape)

        # calculate mean
        desired_shape_after_sum = tuple([(axis if i !=1 else 1) for i, axis in enumerate(x.shape)])
        empirical_mean = ops.divide_scalar(ops.summation(x, (1,)), self.dim).reshape(desired_shape_after_sum).broadcast_to(x.shape)
        
        # calculate variance
        centered = x - empirical_mean
        empirical_variance = ops.divide_scalar(ops.summation(ops.power_scalar(centered, 2), (1,)), self.dim).reshape(desired_shape_after_sum).broadcast_to(x.shape)
        
        return broadcast_weight * (centered / ops.power_scalar(ops.add_scalar(empirical_variance, self.eps), 1/2)) + broadcast_bias
        ### END YOUR SOLUTION


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        if self.training is True:
            dropout_mask = init.randb(*x.shape, p=(1 - self.p), device=x.device, dtype=x.dtype)
            raw_kept = ops.multiply(x, dropout_mask)
            return ops.divide_scalar(raw_kept, 1 - self.p)
        else:
            return x
        ### END YOUR SOLUTION


class Residual(Module):
    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return self.fn(x) + x
        ### END YOUR SOLUTION
