"""Train an MLP on scikit-learn's handwritten-digits dataset with neurograd only.

    python examples/train_digits.py --epochs 40
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neurograd import Tensor, nn, optim


def accuracy(model, X, y) -> float:
    model.eval()
    return float((model(Tensor(X)).data.argmax(1) == y).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default="assets/training_curves.png")
    args = ap.parse_args()

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

    model = nn.Sequential(
        nn.Linear(64, 128, seed=1), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2, seed=2),
        nn.Linear(128, 64, seed=3), nn.ReLU(),
        nn.Linear(64, 10, seed=4),
    )
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    print(f"model parameters: {model.num_parameters():,}")

    history = {"loss": [], "train_acc": [], "test_acc": []}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(X_tr))
        losses = []
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            loss = nn.cross_entropy(model(Tensor(X_tr[idx])), y_tr[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history["loss"].append(float(np.mean(losses)))
        history["train_acc"].append(accuracy(model, X_tr, y_tr))
        history["test_acc"].append(accuracy(model, X_te, y_te))
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d} | loss {history['loss'][-1]:.4f} | "
                  f"train {history['train_acc'][-1]:.3f} | test {history['test_acc'][-1]:.3f}")
    print(f"final test accuracy: {history['test_acc'][-1]:.4f}  ({time.time() - start:.1f}s)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(history["loss"]); ax[0].set(title="Training loss", xlabel="epoch")
        ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["test_acc"], label="test")
        ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        print(f"saved {args.plot}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
