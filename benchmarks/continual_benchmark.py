"""
benchmarks/continual_benchmark.py

Continual learning test: Task A (digits 0-4) → Task B (digits 5-9).
Measures catastrophic forgetting reduction vs SGD baseline.

Metrics:
  - Task A accuracy before Task B training
  - Task A accuracy after Task B training (forgetting)
  - Task B accuracy
  - Backward transfer = TaskA_after - TaskA_before

DAEG should show lower forgetting due to Fisher consolidation.
"""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from daeg import DAEGOptimizer, CONFIG_MASTER

SEED       = 42
EPOCHS_A   = 20
EPOCHS_B   = 20
BATCH_SIZE = 32
LR         = 0.01
DEVICE     = "cpu"
N_CLASSES  = 10


def make_model() -> nn.Sequential:
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 64),  nn.ReLU(),
        nn.Linear(64, N_CLASSES),
    ).to(DEVICE)


def _split_tasks():
    digits = load_digits()
    X, y = digits.data, digits.target.astype(np.int64)
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)

    mask_a = y < 5
    mask_b = y >= 5

    Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(
        X[mask_a], y[mask_a], test_size=0.25, random_state=SEED, stratify=y[mask_a]
    )
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        X[mask_b], y[mask_b], test_size=0.25, random_state=SEED, stratify=y[mask_b]
    )

    to_t = lambda a, dt: torch.tensor(a, dtype=dt, device=DEVICE)
    return (
        to_t(Xa_tr, torch.float32), to_t(ya_tr, torch.long),
        to_t(Xa_te, torch.float32), to_t(ya_te, torch.long),
        to_t(Xb_tr, torch.float32), to_t(yb_tr, torch.long),
        to_t(Xb_te, torch.float32), to_t(yb_te, torch.long),
    )


def _batches(X, y, batch_size, rng):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        sel = idx[start:start + batch_size]
        yield X[sel], y[sel]


def _accuracy(model, X, y) -> float:
    model.eval()
    with torch.no_grad():
        acc = float((model(X).argmax(dim=1) == y).float().mean().item())
    model.train()
    return acc


def run_sgd_baseline(Xa_tr, ya_tr, Xa_te, Xb_tr, yb_tr, Xb_te, ya_te, yb_te) -> dict:
    """Plain SGD: no protection against forgetting."""
    model = make_model()
    opt   = torch.optim.SGD(model.parameters(), lr=LR)
    rng   = np.random.default_rng(SEED)

    for _ in range(EPOCHS_A):
        for xb, yb in _batches(Xa_tr, ya_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    acc_a_before = _accuracy(model, Xa_te, ya_te)

    for _ in range(EPOCHS_B):
        for xb, yb in _batches(Xb_tr, yb_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    acc_a_after = _accuracy(model, Xa_te, ya_te)
    acc_b       = _accuracy(model, Xb_te, yb_te)
    return {
        "acc_a_before": acc_a_before,
        "acc_a_after":  acc_a_after,
        "acc_b":        acc_b,
        "backward_transfer": acc_a_after - acc_a_before,
    }


def run_daeg(Xa_tr, ya_tr, Xa_te, Xb_tr, yb_tr, Xb_te, ya_te, yb_te) -> dict:
    """SGD + DAEG with Fisher consolidation across the task boundary."""
    cfg = copy.deepcopy(CONFIG_MASTER)
    n_batches_a = max(1, len(Xa_tr) // BATCH_SIZE)
    n_batches_b = max(1, len(Xb_tr) // BATCH_SIZE)
    cfg['training']['total_steps'] = (EPOCHS_A + EPOCHS_B) * max(n_batches_a, n_batches_b)
    cfg['model_params']['base_lr'] = LR

    model = make_model()
    opt   = torch.optim.SGD(model.parameters(), lr=LR)
    daeg  = DAEGOptimizer(cfg)
    rng   = np.random.default_rng(SEED)

    total_steps = cfg['training']['total_steps']
    step = 0

    fisher_accum_epochs = max(1, EPOCHS_A // 4)   # accumulate Fisher during final epochs of Task A

    for epoch in range(EPOCHS_A):
        accumulate_this_epoch = epoch >= (EPOCHS_A - fisher_accum_epochs)
        for xb, yb in _batches(Xa_tr, ya_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            logits = model(xb)
            probs  = F.softmax(logits, dim=1).mean(dim=0).detach()
            loss_t = F.cross_entropy(logits, yb)
            loss_t.backward()

            step += 1
            rhythm = min(1.0, step / total_steps)
            loss_val = float(loss_t.item())

            if accumulate_this_epoch:
                grads_dict = {
                    str(id(p)): p.grad.detach().cpu().numpy().ravel().astype(np.float64)
                    for p in model.parameters() if p.grad is not None
                }
                daeg.accumulate_fisher(grads_dict)

            for p in model.parameters():
                if p.grad is None:
                    continue
                p.grad = daeg.modulate_gradient(p.grad, probs, loss_val, rhythm, id(p))
            opt.step()

    weights_dict = {
        str(id(p)): p.data.detach().cpu().numpy().ravel().astype(np.float64)
        for p in model.parameters()
    }
    daeg.finalise_task(weights_dict)

    acc_a_before = _accuracy(model, Xa_te, ya_te)

    for epoch in range(EPOCHS_B):
        for xb, yb in _batches(Xb_tr, yb_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            logits = model(xb)
            probs  = F.softmax(logits, dim=1).mean(dim=0).detach()
            loss_t = F.cross_entropy(logits, yb)
            loss_t.backward()

            step += 1
            rhythm = min(1.0, step / total_steps)
            loss_val = float(loss_t.item())

            for p in model.parameters():
                if p.grad is None:
                    continue
                penalty = daeg.get_consolidation_penalty(str(id(p)), p.data)
                if penalty is not None:
                    p.grad = p.grad + penalty
                p.grad = daeg.modulate_gradient(p.grad, probs, loss_val, rhythm, id(p))
            opt.step()

    acc_a_after = _accuracy(model, Xa_te, ya_te)
    acc_b       = _accuracy(model, Xb_te, yb_te)
    return {
        "acc_a_before": acc_a_before,
        "acc_a_after":  acc_a_after,
        "acc_b":        acc_b,
        "backward_transfer": acc_a_after - acc_a_before,
    }


def run(output_dir: Path = Path("results")) -> dict:
    output_dir.mkdir(exist_ok=True, parents=True)
    data = _split_tasks()
    Xa_tr, ya_tr, Xa_te, ya_te, Xb_tr, yb_tr, Xb_te, yb_te = data

    sgd_result  = run_sgd_baseline(Xa_tr, ya_tr, Xa_te, Xb_tr, yb_tr, Xb_te, ya_te, yb_te)
    daeg_result = run_daeg(Xa_tr, ya_tr, Xa_te, Xb_tr, yb_tr, Xb_te, ya_te, yb_te)

    print("SGD baseline:  ", sgd_result)
    print("DAEG (Fisher): ", daeg_result)

    import json
    with open(output_dir / "continual_benchmark.json", "w") as f:
        json.dump({"sgd": sgd_result, "daeg": daeg_result}, f, indent=2)

    return {"sgd": sgd_result, "daeg": daeg_result}


if __name__ == "__main__":
    run()
