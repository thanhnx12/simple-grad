import numpy as np
import torch


def _sum_to_shape(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum gradients to match an operand's broadcasted shape."""
    if grad.shape == shape:
        return grad

    result = grad
    shape = tuple(shape)

    # Remove leading broadcasted dimensions.
    while result.ndim > len(shape):
        result = result.sum(axis=0)

    if not shape:
        return result.reshape(shape)

    for axis, size in enumerate(shape):
        if size == 1:
            result = result.sum(axis=axis, keepdims=True)

    return result.reshape(shape)


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._backward = lambda: None
        self._prev = set()

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"
    
    @staticmethod
    def from_torch(tensor):
        return Tensor(tensor.detach().cpu().numpy(), requires_grad=tensor.requires_grad)

    def to_torch(self):
        return torch.tensor(self.data, requires_grad=self.requires_grad,
                            dtype=torch.float32)

    def transpose(self):
        out = Tensor(np.swapaxes(self.data, -1, -2), requires_grad=self.requires_grad) 

        def _backward():
            if self.requires_grad:
                self.grad += np.swapaxes(out.grad, -1, -2)

        out._backward = _backward 
        out._prev = {self, }
        return out 
    
    def __add__(self, other):
        assert isinstance(other, Tensor), "Operand must be a Tensor"
        out = Tensor(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        def _backward():
            if self.requires_grad:
                self.grad += _sum_to_shape(out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _sum_to_shape(out.grad, other.data.shape)
        
        out._backward = _backward
        out._prev = {self, other}
        return out

    def __mul__(self, other):
        assert isinstance(other, Tensor), "Operand must be a Tensor"
        out = Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += _sum_to_shape(other.data * out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _sum_to_shape(self.data * out.grad, other.data.shape)

        out._backward = _backward
        out._prev = {self, other}
        return out
    
    def backward(self):
        topo = []
        visited = set()
        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    build_topo(parent)

                topo.append(node)

        build_topo(self)

        self.grad = np.ones_like(self.data)
        for tensor in reversed(topo):
            tensor._backward()
