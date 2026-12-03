# neurograd 🧠

[![CI](https://github.com/amrutaiti10-coder/neurograd/actions/workflows/ci.yml/badge.svg)](https://github.com/amrutaiti10-coder/neurograd/actions)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A **from-scratch deep-learning library** in ~500 lines of NumPy: a reverse-mode automatic
differentiation engine, a PyTorch-style `nn` module system, and optimisers (SGD + momentum, Adam).
No PyTorch, no TensorFlow, no autograd packages.

> Built to demonstrate that I understand what happens *inside* `loss.backward()`, not just how to call it.

## Results

A 17,482-parameter MLP (Linear → BatchNorm → ReLU → Dropout → ... ) trained with neurograd only on
scikit-learn's handwritten digits dataset:

| Metric | Value |
|---|---|
| Test accuracy | **97.5%** |
| Training time (CPU) | ~1 second for 40 epochs |
| Gradient-check tests | **27 passing** (every op verified vs. finite differences) |

![training curves](assets/training_curves.png)

## Features

- **Autograd engine**: dynamic computation graph, topological-sort backprop, gradient accumulation for reused nodes
- **Broadcasting-aware gradients**: `_unbroadcast` sums gradients back to the original operand shape
- **Ops**: `+ - * / **`, `matmul` (1-D, 2-D and batched), `exp`, `log`, `relu`, `leaky_relu`, `tanh`, `sigmoid`, `sum`, `mean`, `reshape`, `transpose`, numerically-stable `log_softmax`/`softmax`, `nll_loss`
- **Layers**: `Linear` (He init), `BatchNorm1d` (running statistics), `Dropout` (inverted), `Sequential`, activations
- **Optimisers**: `SGD` (momentum, weight decay), `Adam` (bias correction, weight decay)
- **Utilities**: `train()/eval()` modes, `state_dict`, `save()/load()`

## Quick start

```bash
git clone https://github.com/amrutaiti10-coder/neurograd && cd neurograd
pip install -e ".[examples,dev]"

pytest                                   # 27 gradient-check + training tests
python examples/train_digits.py          # trains the MLP and saves assets/training_curves.png
```

```python
import numpy as np
from neurograd import Tensor, nn, optim

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
opt = optim.Adam(model.parameters(), lr=0.05)

X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float))
y = np.array([0, 1, 1, 0])                       # XOR

for _ in range(300):
    opt.zero_grad()
    loss = nn.cross_entropy(model(X), y)
    loss.backward()
    opt.step()
```

## How it works

Every operation creates a new `Tensor` that remembers its parents and a closure that knows how to
push gradient to them (the local derivative times the upstream gradient):

```python
def __mul__(self, other):
    out = Tensor(self.data * other.data, ...)
    def _backward():
        self._accum(out.grad * other.data)   # d(a*b)/da = b
        other._accum(out.grad * self.data)   # d(a*b)/db = a
    out._backward = _backward
    return out
```

`backward()` topologically sorts the graph and calls each closure in reverse order.
Correctness is enforced by `tests/test_gradcheck.py`, which compares each op's analytic gradient
against central finite differences `(f(x+ε) − f(x−ε)) / 2ε`.

## Project structure

```
neurograd/
├── neurograd/
│   ├── tensor.py     # autograd engine + differentiable ops
│   ├── nn.py         # Module, Linear, BatchNorm1d, Dropout, losses
│   └── optim.py      # SGD, Adam
├── tests/test_gradcheck.py
├── examples/train_digits.py
└── .github/workflows/ci.yml
```

## Possible extensions

Convolution + pooling layers, an LSTM cell, learning-rate schedulers, GPU backend via CuPy.

## License

MIT
