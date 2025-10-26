import numpy as np

from simplegrad.tensor import Tensor
from simplegrad.optim import SGD


def _tensor(values):
    return Tensor(np.array(values, dtype=np.float32), requires_grad=True)


def test_sgd_step_updates_parameters():
    param = _tensor([1.0, 2.0])
    param.grad = np.array([0.5, -0.25], dtype=np.float32)
    opt = SGD([param], lr=0.1)

    opt.step()

    expected = np.array([0.95, 2.025], dtype=np.float32)
    np.testing.assert_allclose(param.data, expected)


def test_sgd_zero_grad_resets_gradients():
    param = _tensor([3.0, -4.0])
    param.grad = np.array([1.0, -2.0], dtype=np.float32)
    opt = SGD([param], lr=0.1)

    opt.zero_grad()

    np.testing.assert_allclose(param.grad, np.array([0.0, 0.0], dtype=np.float32))
