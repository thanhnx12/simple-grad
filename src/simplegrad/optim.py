import numpy as np
from .tensor import Tensor


class Optimizer:
    def __init__(self, params: Tensor):
        self.params = list(params)
        if not self.params:
            raise ValueError("Optimizer requires at least one parameter")
    def zero_grad(self):
        for param in self.params:
            if param is not None:
                param.grad.fill(0)

class SGD(Optimizer):
    def __init__(self, params, lr = 0.01):
        super().__init__(params)
        self.lr = lr
    def step(self):
        for param in self.params:
            if param is not None:
                param.data -= self.lr * param.grad