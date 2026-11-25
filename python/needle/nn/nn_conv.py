"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Conv(Module):
    """
    Multi-channel 2D convolutional layer
    IMPORTANT: Accepts inputs in NCHW format, outputs also in NCHW format
    Only supports padding=same
    No grouped convolution or dilation
    Only supports square kernels
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.kaiming_uniform(
            fan_in=in_channels * kernel_size * kernel_size,
            fan_out=out_channels * kernel_size * kernel_size,
            shape=(kernel_size, kernel_size, in_channels, out_channels),
            device=device, dtype=dtype
        ))
        bias_interval_bound = 1 / ((in_channels * kernel_size * kernel_size) ** (1/2))
        self.bias = Parameter(init.rand(
            out_channels,
            low=-bias_interval_bound, high=bias_interval_bound,
            device=device, dtype=dtype
        )) if bias else None
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        conv_input = x.transpose(axes=(1, 2)).transpose(axes=(2, 3))  # (N, C, H, W) to (N, H, W, C)
        padding = (self.kernel_size - 1) // 2  # ensure input and output dims are the samed
        conv_output = ops.conv(a=conv_input, b=self.weight, stride=self.stride, padding=padding)
        if self.bias is not None:
            conv_output = conv_output + (self.bias).reshape((1, 1, 1, *(self.bias.shape))).broadcast_to(conv_output.shape)
        out = conv_output.transpose(axes=(2, 3)).transpose(axes=(1, 2))  # (N, H, W, C) to (N, C, H, W)
        return out
        ### END YOUR SOLUTION