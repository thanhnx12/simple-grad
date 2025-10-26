import numpy as np
import torch

from .tensor import Tensor


def relu(tensor):
    out = Tensor(np.maximum(0, tensor.data), requires_grad=tensor.requires_grad)

    def _backward():
        if tensor.requires_grad:
            tensor.grad += (tensor.data > 0) * out.grad

    out._backward = _backward
    out._prev = {tensor, }
    return out


def sigmoid(tensor):
    out = Tensor(1 / (1 + np.exp(-tensor.data)), requires_grad=tensor.requires_grad)

    def _backward():
        if tensor.requires_grad:
            tensor.grad += out.data * (1 - out.data) * out.grad

    out._backward = _backward
    out._prev = {tensor, }
    return out


def matmul(tensor1, tensor2):
    assert isinstance(tensor2, Tensor), "Operand must be a Tensor"
    out = Tensor(tensor1.data @ tensor2.data, requires_grad=tensor1.requires_grad or tensor2.requires_grad)

    def _backward():
        if tensor1.requires_grad:
            tensor1.grad += out.grad @ tensor2.data.T
        if tensor2.requires_grad:
            tensor2.grad += tensor1.data.T @ out.grad

    out._backward = _backward
    out._prev = {tensor1, tensor2}
    return out
def conv2d(input_tensor, weight, bias=None):
    assert isinstance(input_tensor, Tensor) and isinstance(weight, Tensor), "Operands must be Tensors"
    if bias is not None:
        assert isinstance(bias, Tensor), "Bias must be a Tensor"
        
    x = input_tensor.data
    w = weight.data
    b = bias.data if bias is not None else None
    
    B, C, H, W = x.shape
    K, _, R, S = w.shape
    
    assert H >= R and W >= S, "Kernel larger than input"
    
    OH = H - R + 1
    OW = W - S + 1
    out_data = np.zeros((B, K, OH, OW), dtype=np.float32)
    
    for n in range(B):
        for oc in range(K):
            for i in range(OH):
                for j in range(OW):
                    region = x[n, :, i: i+R, j : j+S]
                    out_data[n][oc][i][j] = np.sum(region * w[oc])
                    if bias:
                        out_data[n][oc][i][j] += bias.data[oc]
    requires_grad = input_tensor.requires_grad or weight.requires_grad or (bias.requires_grad if bias is not None else False)
    out = Tensor(out_data, requires_grad=requires_grad)
    
    def _backward():
        for n in range(B):
            for oc in range(K):
                for i in range(OH):
                    for j in range(OW):
                        grad_val = out.grad[n,oc,i,j]
                        if weight.requires_grad:
                            weight.grad[oc] += grad_val * x[n,:,i:i+R,j:j+S]
                        if input_tensor.requires_grad:
                            input_tensor.grad[n,:,i:i+R,j:j+S] += grad_val * w[oc]
                        if bias is not None:
                            if bias.requires_grad:
                                bias.grad[oc] += grad_val
    out._backward = _backward
    prev = {input_tensor, weight}
    if bias is not None:
        prev.add(bias)
    out._prev = prev

    return out
    
