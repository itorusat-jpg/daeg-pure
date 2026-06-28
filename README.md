# DAEG PURE

© 2026 Pavlov Kirill Leonidovich. Proprietary. All rights reserved.
Contact: itorusat@gmail.com

An interpretable, bio-mimetic gradient stabiliser for noisy, large-scale, and
continual-learning training. Drop it on top of plain SGD — no Adam dependency
inside the modulator itself.

DAEG exists because adaptive optimizers compress training dynamics into
per-parameter moment estimates that are hard to inspect. DAEG instead exposes
a small, auditable set of φ-harmonic signals — cognitive state, auto-λ,
γ-step, balance factor — at every step.

## Install

```bash
pip install -e ".[dev,server]"
```

## Quickstart

```python
import torch
from daeg import DAEGOptimizer, CONFIG_DEFAULT

model = torch.nn.Linear(64, 10)
sgd   = torch.optim.SGD(model.parameters(), lr=0.01)
daeg  = DAEGOptimizer(CONFIG_DEFAULT)

logits = model(x)
loss   = torch.nn.functional.cross_entropy(logits, y)
loss.backward()

probs = torch.softmax(logits, dim=1).mean(dim=0).detach()
for p in model.parameters():
    p.grad = daeg.modulate_gradient(p.grad, probs, loss.item(), rhythm, id(p))

sgd.step()
sgd.zero_grad()
```

## Architecture

```
daeg/        core engine — 13-stage gradient pipeline (DAEGOptimizer, DAEGPort, FastDAEGEngine)
api/         FastAPI gateway — auth, sessions, /modulate endpoint
client/      PyTorch drop-in optimizer (remote / local / auto hybrid mode)
web/         FastAPI + Jinja2 Observatory (docs, benchmarks, telemetry, portal)
benchmarks/  noise sweep, continual learning, scale/perf benchmarks
tests/       pytest suite (13-stage integrity, API, benchmarks)
docker/      production Docker Compose stack
```

## The pipeline

Each parameter gradient passes through 13 stages: Φ-Π oscillation engine →
dynamic logic membrane → 10-state cognitive machine (R6 dwell-time
hysteresis) → meta-auto-tuner → Fisher-protected auto-rubber damping →
Bayesian confidence → living-memory balance (R1 capped) → anti-vanishing
guard → clip to [−φ, φ] (R2) → PRIDE L2 bonus (R5) → Fisher consolidation
penalty → momentum.

Two engines implement the same math:

- `daeg/_engine.py` (`DAEGPort`) — pure-numpy reference, one call per parameter.
- `daeg/_fast_engine.py` (`FastDAEGEngine`) — vectorised, one call over the
  full concatenated gradient. Verified numerically identical to `DAEGPort`
  in `tests/test_fast_engine.py`.

## Benchmarks

```bash
python benchmarks/noise_benchmark.py      # accuracy & gradient stability vs label noise
python benchmarks/continual_benchmark.py  # catastrophic-forgetting reduction via Fisher
python benchmarks/scale_benchmark.py      # DAEGOptimizer vs FastDAEGEngine throughput
python benchmarks/run_all.py              # all three, results/ output
```

### Results (from `results/noise_benchmark.csv`)

Digits dataset, label noise sweep, SGD baseline vs DAEG (default config) vs
DAEG (master/tuned config):

| Noise | SGD acc | DAEG_DEFAULT acc | DAEG_MASTER acc | SGD grad_std | DAEG_MASTER grad_std |
|---|---|---|---|---|---|
| 0.0 | 0.367 | 0.662 | 0.667 | 0.111 | 0.188 |
| 0.1 | 0.364 | 0.602 | 0.611 | 0.110 | 0.167 |
| 0.2 | 0.371 | 0.653 | 0.667 | 0.111 | 0.153 |
| 0.3 | 0.320 | 0.542 | 0.556 | 0.105 | 0.126 |
| 0.4 | 0.347 | 0.469 | 0.473 | 0.122 | 0.151 |
| 0.5 | 0.289 | 0.480 | 0.509 | 0.107 | 0.120 |

DAEG consistently outperforms plain SGD on accuracy across all noise levels
on this dataset; see `results/noise_benchmark.csv` for the full sweep
(noise up to 0.6) and `results/noise_with_continuum_active.csv` for the
Continuum-enabled variant.

## API server

```bash
docker compose -f docker/docker-compose.yml up -d
curl http://localhost:8000/health    # {"status": "ok"}
curl http://localhost:8000/ready     # {"status": "ready"}
curl http://localhost:8080/          # Observatory UI
```

## Testing

```bash
pytest tests/ -v --cov=daeg --cov-report=term-missing
```

## Constraints

The math in `daeg/core.py`, `daeg/_engine.py`, `daeg/fisher.py`,
`daeg/meta_tuner.py`, `daeg/states.py`, `daeg/memory.py`, `daeg/logic.py`,
`daeg/oscillators.py`, `daeg/metrics.py`, and `daeg/embeddings.py` is
validated and must not be altered — only the φ-harmonic constants were moved
into `daeg/_constants.py` for single-source-of-truth import.
