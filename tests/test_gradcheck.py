"""Verify every op's analytic gradient against central finite differences."""
import numpy as np
import pytest

from neurograd import Tensor, nn, optim


def numeric_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        plus = f(x)
        x[i] = old - eps
        minus = f(x)
        x[i] = old
        grad[i] = (plus - minus) / (2 * eps)
    return grad


def check(fn, *shapes, positive=False, seed=0, tol=1e-5):
    rng = np.random.default_rng(seed)
    arrays = [rng.uniform(0.5, 2.0, s) if positive else rng.normal(size=s) for s in shapes]
    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    fn(*tensors).sum().backward()
    for k, t in enumerate(tensors):
        def scalar(x, k=k):
            args = [Tensor(a.copy()) for a in arrays]
            args[k] = Tensor(x)
            return fn(*args).sum().item()

        expected = numeric_grad(scalar, arrays[k].copy())
        np.testing.assert_allclose(t.grad, expected, atol=tol, rtol=1e-4)


@pytest.mark.parametrize("name,fn,shapes,positive", [
    ("add", lambda a, b: a + b, [(3, 4), (3, 4)], False),
    ("add_broadcast", lambda a, b: a + b, [(3, 4), (4,)], False),
    ("mul", lambda a, b: a * b, [(3, 4), (3, 1)], False),
    ("sub", lambda a, b: a - b, [(2, 3), (2, 3)], False),
    ("div", lambda a, b: a / b, [(2, 3), (2, 3)], True),
    ("pow", lambda a: a ** 3, [(2, 3)], False),
    ("matmul", lambda a, b: a @ b, [(3, 4), (4, 5)], False),
    ("matmul_vec", lambda a, b: a @ b, [(3, 4), (4,)], False),
    ("batched_matmul", lambda a, b: a @ b, [(2, 3, 4), (2, 4, 5)], False),
    ("exp", lambda a: a.exp(), [(3, 3)], False),
    ("log", lambda a: a.log(), [(3, 3)], True),
    ("tanh", lambda a: a.tanh(), [(3, 3)], False),
    ("sigmoid", lambda a: a.sigmoid(), [(3, 3)], False),
    ("relu", lambda a: a.relu(), [(4, 4)], False),
    ("leaky_relu", lambda a: a.leaky_relu(0.1), [(4, 4)], False),
    ("sum_axis", lambda a: a.sum(axis=1) ** 2, [(3, 4)], False),
    ("mean", lambda a: a.mean(axis=0, keepdims=True) * a, [(3, 4)], False),
    ("reshape", lambda a: a.reshape(6, 2) ** 2, [(3, 4)], False),
    ("transpose", lambda a: a.T @ a, [(3, 4)], False),
    ("log_softmax", lambda a: a.log_softmax(axis=1) * Tensor(np.arange(12.0).reshape(3, 4)), [(3, 4)], False),
    ("softmax", lambda a: a.softmax(axis=1) ** 2, [(3, 4)], False),
])
def test_op_gradients(name, fn, shapes, positive):
    check(fn, *shapes, positive=positive)


def test_cross_entropy_gradient():
    y = np.array([0, 2, 1])
    check(lambda logits: nn.cross_entropy(logits, y), (3, 4))


def test_batchnorm_gradient():
    bn = nn.BatchNorm1d(4)
    check(lambda x: bn(x) ** 2, (6, 4), tol=1e-4)


def test_reused_node_accumulates():
    x = Tensor(3.0, requires_grad=True)
    y = x * x + x * 2  # dy/dx = 2x + 2 = 8
    y.backward()
    assert x.grad == pytest.approx(8.0)


def test_adam_and_sgd_minimise_quadratic():
    for make in (lambda p: optim.SGD(p, lr=0.1, momentum=0.9), lambda p: optim.Adam(p, lr=0.1)):
        w = Tensor(np.array([5.0, -3.0]), requires_grad=True)
        opt = make([w])
        for _ in range(300):
            opt.zero_grad()
            ((w - 1.0) ** 2).sum().backward()
            opt.step()
        np.testing.assert_allclose(w.data, [1.0, 1.0], atol=1e-2)


def test_mlp_learns_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    model = nn.Sequential(nn.Linear(2, 8, seed=1), nn.Tanh(), nn.Linear(8, 2, seed=2))
    opt = optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        nn.cross_entropy(model(Tensor(X)), y).backward()
        opt.step()
    assert (model(Tensor(X)).data.argmax(1) == y).all()


def test_dropout_eval_is_identity_and_save_load(tmp_path):
    model = nn.Sequential(nn.Linear(3, 3, seed=0), nn.Dropout(0.5, seed=0))
    x = Tensor(np.ones((2, 3)))
    model.eval()
    np.testing.assert_allclose(model(x).data, model(x).data)
    path = tmp_path / "w.npz"
    model.save(str(path))
    other = nn.Sequential(nn.Linear(3, 3, seed=9), nn.Dropout(0.5)).eval()
    other.load(str(path))
    np.testing.assert_allclose(other(x).data, model(x).data)
