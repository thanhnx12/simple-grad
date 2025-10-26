import numpy as np

from .ops import matmul, conv2d
from .tensor import Tensor

class Module:
    def parameters(self):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)
    

class Linear(Module):
    def __init__(self, in_features, out_features):
        self.weight = Tensor(np.random.randn(in_features, out_features) * 0.01, requires_grad=True)
        self.bias = Tensor(np.zeros(out_features), requires_grad=True)
    
    def __call__(self, x):
        return matmul(x, self.weight.transpose()) + self.bias

    def parameters(self):
        return [self.weight, self.bias]
    
    def load_state_dict(self, state_dict):
        self.weight.data = state_dict["weight"].detach().numpy()
        self.bias.data = state_dict["bias"].detach().numpy()

    def state_dict(self):
        return dict(
            weight=self.weight.data,
            bias=self.bias.data,
        )

class Conv2d(Module):
    def __init__(self, K, C, R, S, stride = 1, dilation = 1, padding = 0, bias = True):
        assert stride == 1, "Only stride=1 is supported"
        assert dilation == 1, "Only dilation=1 is supported"
        assert padding == 0, "Only padding=0 is supported"

        self.weight = Tensor(np.random.randn(K, C, R, S).astype(np.float32) * 0.01, requires_grad=True)
        self.bias = Tensor(np.zeros(K, dtype=np.float32), requires_grad=True) if bias else None
    
    def __call__(self, x):
        return conv2d(x, self.weight, self.bias)

    def parameters(self):
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params

    def load_state_dict(self, state_dict):
        self.weight.data = state_dict["weight"].detach().numpy()
        if self.bias is not None and "bias" in state_dict:
            self.bias.data = state_dict["bias"].detach().numpy()

    def state_dict(self):
        state = dict(weight=self.weight.data)
        if self.bias is not None:
            state["bias"] = self.bias.data
        return state
