"""
benchmarks/scale_benchmark.py

Measures DAEG overhead at different model sizes:
  10K params   → small MLP
  100K params  → medium MLP
  1M params    → large MLP (representative of production inference heads)

Reports: ms per step (DAEGOptimizer path), ms per step (FastDAEGEngine path),
         gradient norm stability (std over 100 steps).
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from daeg import DAEGOptimizer, CONFIG_DEFAULT
from daeg._fast_engine import FastDAEGEngine

SEED       = 42
N_STEPS    = 100
N_WARMUP   = 5
N_LAYERS   = 8   # many small parameter tensors — this is where FastDAEGEngine
                 # eliminates per-tensor Python call overhead (DAEGOptimizer
                 # path calls modulate_gradient once per tensor; FastDAEGEngine
                 # makes a single call over the concatenated flat gradient).
SIZES      = {
    "10K":  35,
    "100K": 112,
    "1M":   354,
}


def _mlp_for_target(hidden: int, n_layers: int = N_LAYERS) -> nn.Sequential:
    torch.manual_seed(SEED)
    layers = []
    for _ in range(n_layers):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*layers)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _bench_optimizer_path(model: nn.Module, cfg: dict, n_steps: int, n_warmup: int) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['training']['total_steps'] = n_steps + n_warmup
    daeg = DAEGOptimizer(cfg)

    n_classes = list(model.parameters())[-1].shape[0]
    probs = torch.full((n_classes,), 1.0 / n_classes)

    grad_norms, durations = [], []
    for step in range(n_steps + n_warmup):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        loss = float(np.random.uniform(0.1, 1.0))
        rhythm = min(1.0, (step + 1) / (n_steps + n_warmup))

        t0 = time.perf_counter()
        for p in model.parameters():
            p.grad = daeg.modulate_gradient(p.grad, probs, loss, rhythm, id(p))
        dt = time.perf_counter() - t0

        if step >= n_warmup:
            durations.append(dt)
            gn = float(np.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters())))
            grad_norms.append(gn)

    return {
        "ms_per_step": float(np.mean(durations) * 1000.0),
        "grad_norm_std": float(np.std(grad_norms)),
    }


def _bench_fast_path(n_params: int, cfg: dict, n_steps: int, n_warmup: int) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['training']['total_steps'] = n_steps + n_warmup
    engine = FastDAEGEngine(cfg, total_params=n_params)

    n_classes = 10
    probs = np.full(n_classes, 1.0 / n_classes)
    rng = np.random.default_rng(SEED)

    grad_norms, durations = [], []
    for step in range(n_steps + n_warmup):
        flat_grad = rng.standard_normal(n_params).astype(np.float64)
        loss = float(rng.uniform(0.1, 1.0))
        rhythm = min(1.0, (step + 1) / (n_steps + n_warmup))

        t0 = time.perf_counter()
        out = engine.step(flat_grad, probs, loss, rhythm)
        dt = time.perf_counter() - t0

        if step >= n_warmup:
            durations.append(dt)
            grad_norms.append(float(np.linalg.norm(out)))

    return {
        "ms_per_step": float(np.mean(durations) * 1000.0),
        "grad_norm_std": float(np.std(grad_norms)),
    }


def run() -> dict:
    results = {}
    for label, hidden in SIZES.items():
        model = _mlp_for_target(hidden)
        n_params = _count_params(model)

        opt_path  = _bench_optimizer_path(model, CONFIG_DEFAULT, N_STEPS, N_WARMUP)
        fast_path = _bench_fast_path(n_params, CONFIG_DEFAULT, N_STEPS, N_WARMUP)

        results[label] = {
            "n_params": n_params,
            "optimizer_path": opt_path,
            "fast_path": fast_path,
            "speedup": opt_path["ms_per_step"] / max(fast_path["ms_per_step"], 1e-9),
        }
        print(f"[{label}] n_params={n_params:,} "
              f"optimizer={opt_path['ms_per_step']:.4f}ms "
              f"fast={fast_path['ms_per_step']:.4f}ms "
              f"speedup={results[label]['speedup']:.1f}x")

    return results


if __name__ == "__main__":
    import json
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True, parents=True)
    res = run()
    with open(out_dir / "scale_benchmark.json", "w") as f:
        json.dump(res, f, indent=2)
