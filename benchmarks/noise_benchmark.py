"""
benchmarks/noise_benchmark.py

Sweeps label noise from 0% to 60% and compares:
  - SGD baseline
  - SGD + DAEG PURE (CONFIG_DEFAULT)
  - SGD + DAEG PURE (CONFIG_MASTER)

Reports accuracy, gradient std, and cognitive state frequency distribution
at each noise level. Saves results to CSV + PNG.

This benchmark demonstrates DAEG's core value proposition:
stability under noise without sacrificing clean-data performance.
"""
import copy
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from daeg import DAEGOptimizer, CONFIG_DEFAULT, CONFIG_MASTER

NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
SEED         = 42
EPOCHS       = 40
BATCH_SIZE   = 32
LR           = 0.01
DEVICE       = "cpu"
N_CLASSES    = 10


def inject_noise(y: np.ndarray, noise: float, n_classes: int = N_CLASSES) -> np.ndarray:
    """Randomly flip `noise` fraction of labels uniformly."""
    rng = np.random.default_rng(SEED)
    y_np = y.copy()
    n_corrupt = int(noise * len(y_np))
    idx = rng.choice(len(y_np), size=n_corrupt, replace=False)
    y_np[idx] = rng.integers(0, n_classes, size=n_corrupt)
    return y_np


def make_model() -> nn.Sequential:
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64),  nn.ReLU(),
        nn.Linear(64, N_CLASSES),
    ).to(DEVICE)


def _batches(X, y, batch_size, rng):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        sel = idx[start:start + batch_size]
        yield X[sel], y[sel]


def train_sgd(X_tr, y_tr, X_te, y_te, epochs=EPOCHS, lr=LR):
    """Plain SGD baseline."""
    model = make_model()
    opt   = torch.optim.SGD(model.parameters(), lr=lr)
    rng   = np.random.default_rng(SEED)

    last_epoch_grad_norms = []
    for epoch in range(epochs):
        epoch_grad_norms = []
        for xb, yb in _batches(X_tr, y_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            gn = float(np.sqrt(sum(
                p.grad.detach().pow(2).sum().item()
                for p in model.parameters() if p.grad is not None
            )))
            epoch_grad_norms.append(gn)
            opt.step()
        if epoch == epochs - 1:
            last_epoch_grad_norms = epoch_grad_norms

    model.eval()
    with torch.no_grad():
        acc = float((model(X_te).argmax(dim=1) == y_te).float().mean().item())
    grad_std = float(np.std(last_epoch_grad_norms)) if last_epoch_grad_norms else 0.0
    return acc, grad_std, {}


def train_daeg(X_tr, y_tr, X_te, y_te, config, epochs=EPOCHS, lr=LR):
    """SGD + DAEG PURE modulation."""
    cfg = copy.deepcopy(config)
    n_batches_per_epoch = max(1, len(X_tr) // BATCH_SIZE)
    cfg['training']['total_steps'] = epochs * n_batches_per_epoch
    cfg['model_params']['base_lr'] = lr

    model = make_model()
    opt   = torch.optim.SGD(model.parameters(), lr=lr)
    daeg  = DAEGOptimizer(cfg)
    rng   = np.random.default_rng(SEED)

    total_steps = cfg['training']['total_steps']
    step = 0
    last_epoch_grad_norms = []
    state_counts: Counter = Counter()

    for epoch in range(epochs):
        epoch_grad_norms = []
        for xb, yb in _batches(X_tr, y_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            logits = model(xb)
            probs  = F.softmax(logits, dim=1).mean(dim=0).detach()
            loss_t = F.cross_entropy(logits, yb)
            loss_t.backward()

            step += 1
            rhythm = min(1.0, step / total_steps)
            raw_gn = float(np.sqrt(sum(
                p.grad.detach().pow(2).sum().item()
                for p in model.parameters() if p.grad is not None
            )))
            epoch_grad_norms.append(raw_gn)

            loss_val = float(loss_t.item())
            for p in model.parameters():
                if p.grad is None:
                    continue
                p.grad = daeg.modulate_gradient(
                    p.grad, probs, loss_val, rhythm, id(p)
                )
            state_counts[daeg.state_manager.current_state] += 1
            opt.step()

        if epoch == epochs - 1:
            last_epoch_grad_norms = epoch_grad_norms

    model.eval()
    with torch.no_grad():
        acc = float((model(X_te).argmax(dim=1) == y_te).float().mean().item())
    grad_std = float(np.std(last_epoch_grad_norms)) if last_epoch_grad_norms else 0.0
    return acc, grad_std, dict(state_counts)


def run(output_dir: Path = Path("results"), epochs: int = EPOCHS) -> list[dict]:
    output_dir.mkdir(exist_ok=True, parents=True)

    digits = load_digits()
    X_all, y_all = digits.data, digits.target.astype(np.int64)
    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_all, y_all, test_size=0.25, random_state=SEED, stratify=y_all
    )
    scaler = StandardScaler().fit(X_train_raw)
    X_train_s = scaler.transform(X_train_raw)
    X_test_s  = scaler.transform(X_test_raw)

    X_test  = torch.tensor(X_test_s, dtype=torch.float32, device=DEVICE)
    y_test  = torch.tensor(y_test, dtype=torch.long, device=DEVICE)

    results = []
    for noise in NOISE_LEVELS:
        y_train_noisy = inject_noise(y_train_raw, noise)
        X_train = torch.tensor(X_train_s, dtype=torch.float32, device=DEVICE)
        y_train = torch.tensor(y_train_noisy, dtype=torch.long, device=DEVICE)

        runs = [
            ("SGD",          lambda: train_sgd(X_train, y_train, X_test, y_test, epochs=epochs)),
            ("DAEG_DEFAULT", lambda: train_daeg(X_train, y_train, X_test, y_test, CONFIG_DEFAULT, epochs=epochs)),
            ("DAEG_MASTER",  lambda: train_daeg(X_train, y_train, X_test, y_test, CONFIG_MASTER, epochs=epochs)),
        ]
        for name, fn in runs:
            acc, grad_std, state_hist = fn()
            results.append({
                "noise": noise, "optimizer": name,
                "accuracy": acc, "grad_std": grad_std,
                "state_histogram": state_hist,
            })
            print(f"noise={noise:.1f} optimizer={name:12s} "
                  f"acc={acc:.4f} grad_std={grad_std:.4f}")

    _save_csv(results, output_dir / "noise_benchmark.csv")
    _save_plot(results, output_dir / "noise_benchmark.png")
    return results


def _save_csv(results: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["noise", "optimizer", "accuracy", "grad_std"])
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in ["noise", "optimizer", "accuracy", "grad_std"]})


def _save_plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name in ["SGD", "DAEG_DEFAULT", "DAEG_MASTER"]:
        xs = [r["noise"] for r in results if r["optimizer"] == name]
        ys_acc = [r["accuracy"] for r in results if r["optimizer"] == name]
        ys_std = [r["grad_std"] for r in results if r["optimizer"] == name]
        axes[0].plot(xs, ys_acc, marker="o", label=name)
        axes[1].plot(xs, ys_std, marker="o", label=name)

    axes[0].set_xlabel("Label noise")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Accuracy vs noise")
    axes[0].legend()

    axes[1].set_xlabel("Label noise")
    axes[1].set_ylabel("Gradient norm std (last epoch)")
    axes[1].set_title("Gradient stability vs noise")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _parse_args() -> "argparse.Namespace":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                         help=f"Epochs per (noise level, optimizer) run (default: {EPOCHS}).")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                         help="Directory to write noise_benchmark.csv / .png to.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(output_dir=args.output_dir, epochs=args.epochs)
