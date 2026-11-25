"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        ### BEGIN YOUR SOLUTION
        for param in self.params:
            current_value = self.u.setdefault(param, ndl.init.zeros_like(param))
            gradient = param.grad.data + (self.weight_decay * param.data)
            self.u[param] = self.momentum * current_value + (1 - self.momentum) * gradient
            param.data = ndl.Tensor(param.data - self.lr * self.u[param], dtype=param.dtype)
        ### END YOUR SOLUTION

    def clip_grad_norm(self, max_norm=0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        ### BEGIN YOUR SOLUTION
        old_t = self.t
        new_t = old_t + 1
        for param in self.params:
            current_value_m = self.m.setdefault(param, ndl.init.zeros_like(param))
            current_value_v = self.v.setdefault(param, ndl.init.zeros_like(param))
            gradient = param.grad.data + (self.weight_decay * param.data)
            self.m[param] = self.beta1 * current_value_m + (1 - self.beta1) * gradient
            self.v[param] = self.beta2 * current_value_v + (1 - self.beta2) * ndl.ops.power_scalar(gradient, 2)
            bias_corrected_m = self.m[param] / (1 - self.beta1 ** new_t)
            bias_corrected_v = self.v[param] / (1 - self.beta2 ** new_t)
            fraction_term = (self.lr * bias_corrected_m) / (bias_corrected_v ** 0.5 + self.eps)
            param.data = ndl.Tensor(param.data - fraction_term, dtype=param.dtype)
        self.t = new_t
        ### END YOUR SOLUTION
