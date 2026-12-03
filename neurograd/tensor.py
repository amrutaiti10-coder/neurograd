"""Reverse-mode automatic differentiation on top of NumPy.

A `Tensor` wraps an ``np.ndarray`` and records the operations that produced it,
building a dynamic computation graph. Calling ``loss.backward()`` walks the graph
in reverse topological order and accumulates gradients (the chain rule).
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum `grad` over the axes that NumPy broadcasting expanded, so that it
    matches the original operand `shape`."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 1000  # make NumPy defer to our reflected operators

    def __init__(self, data, requires_grad: bool = False, _children: Iterable = (), _op: str = ""):
        self.data = np.asarray(data.data if isinstance(data, Tensor) else data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._backward: Callable[[], None] = lambda: None
        self._prev = tuple(_children)
        self._op = _op

    # ------------------------------------------------------------------ utils
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def item(self) -> float:
        return float(self.data)

    def numpy(self) -> np.ndarray:
        return self.data

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy())

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op='{self._op}', requires_grad={self.requires_grad})"

    @staticmethod
    def _wrap(x) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data, children, op) -> "Tensor":
        needs = any(c.requires_grad for c in children)
        # Only keep operands that need gradients: constants never join the graph.
        kept = tuple(c for c in children if c.requires_grad) if needs else ()
        return Tensor(data, requires_grad=needs, _children=kept, _op=op)

    def _accum(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        grad = _unbroadcast(grad, self.data.shape)
        self.grad = grad.copy() if self.grad is None else self.grad + grad

    # -------------------------------------------------------------- backprop
    def backward(self, grad: np.ndarray | None = None) -> None:
        topo, seen = [], set()

        def build(node: "Tensor"):
            if id(node) not in seen:
                seen.add(id(node))
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
        for node in reversed(topo):
            if node.grad is not None:
                node._backward()

    def zero_grad(self) -> None:
        self.grad = None

    # ------------------------------------------------------------ arithmetic
    def __add__(self, other):
        other = self._wrap(other)
        out = self._make(self.data + other.data, (self, other), "+")

        def _backward():
            self._accum(out.grad)
            other._accum(out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = self._make(self.data * other.data, (self, other), "*")

        def _backward():
            self._accum(out.grad * other.data)
            other._accum(out.grad * self.data)

        out._backward = _backward
        return out

    def __pow__(self, exponent: float):
        assert isinstance(exponent, (int, float)), "only scalar exponents are supported"
        out = self._make(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            self._accum(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __rsub__(self, other):
        return self._wrap(other) + (-self)

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1

    def __rtruediv__(self, other):
        return self._wrap(other) * self ** -1

    __radd__ = __add__
    __rmul__ = __mul__

    def matmul(self, other):
        other = self._wrap(other)
        out = self._make(self.data @ other.data, (self, other), "@")

        def _backward():
            g = out.grad
            a, b = self.data, other.data
            if a.ndim == 1 and b.ndim == 1:
                self._accum(g * b)
                other._accum(g * a)
                return
            a2 = a[None, :] if a.ndim == 1 else a
            b2 = b[:, None] if b.ndim == 1 else b
            g2 = g
            if a.ndim == 1:
                g2 = g2[None, ...]
            if b.ndim == 1:
                g2 = g2[..., None]
            ga = g2 @ np.swapaxes(b2, -1, -2)
            gb = np.swapaxes(a2, -1, -2) @ g2
            self._accum(ga.reshape(a.shape) if a.ndim == 1 else ga)
            other._accum(gb.reshape(b.shape) if b.ndim == 1 else gb)

        out._backward = _backward
        return out

    __matmul__ = matmul

    # -------------------------------------------------------- unary functions
    def exp(self):
        out = self._make(np.exp(self.data), (self,), "exp")

        def _backward():
            self._accum(out.grad * out.data)

        out._backward = _backward
        return out

    def log(self):
        out = self._make(np.log(self.data), (self,), "log")

        def _backward():
            self._accum(out.grad / self.data)

        out._backward = _backward
        return out

    def relu(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            self._accum(out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def leaky_relu(self, slope: float = 0.01):
        out = self._make(np.where(self.data > 0, self.data, slope * self.data), (self,), "leaky_relu")

        def _backward():
            self._accum(out.grad * np.where(self.data > 0, 1.0, slope))

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def _backward():
            self._accum(out.grad * (1.0 - t ** 2))

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        out = self._make(s, (self,), "sigmoid")

        def _backward():
            self._accum(out.grad * s * (1.0 - s))

        out._backward = _backward
        return out

    # ------------------------------------------------------------- reductions
    def sum(self, axis=None, keepdims: bool = False):
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.data.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False):
        count = self.data.size if axis is None else np.prod(
            [self.data.shape[a] for a in (axis if isinstance(axis, tuple) else (axis,))]
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    # -------------------------------------------------------------- reshaping
    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        out = self._make(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            self._accum(out.grad.reshape(self.data.shape))

        out._backward = _backward
        return out

    def transpose(self, *axes):
        axes = axes or None
        out = self._make(np.transpose(self.data, axes), (self,), "T")

        def _backward():
            inv = None if axes is None else np.argsort(axes)
            self._accum(np.transpose(out.grad, inv))

        out._backward = _backward
        return out

    # ------------------------------------------------------ softmax / losses
    def log_softmax(self, axis: int = -1):
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        lse = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        out = self._make(shifted - lse, (self,), "log_softmax")

        def _backward():
            soft = np.exp(out.data)
            self._accum(out.grad - soft * out.grad.sum(axis=axis, keepdims=True))

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1):
        return self.log_softmax(axis).exp()

    def nll_loss(self, targets: np.ndarray):
        """Mean negative log-likelihood of integer `targets` given log-probabilities."""
        targets = np.asarray(targets, dtype=int)
        n = self.data.shape[0]
        out = self._make(-self.data[np.arange(n), targets].mean(), (self,), "nll")

        def _backward():
            g = np.zeros_like(self.data)
            g[np.arange(n), targets] = -1.0 / n
            self._accum(g * out.grad)

        out._backward = _backward
        return out
