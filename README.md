# DAEG PURE
© 2026 Pavlov Kirill Leonidovich.
Proprietary. All rights reserved.
Contact: itorusat@gmail.com

## What is it
Bio-mimetic gradient stabiliser built on the Golden Ratio φ. Modulates
gradients through a 10-state cognitive machine without Adam dependency.
Designed for noisy and unstable training data.

## Key Results

Digits dataset, label noise sweep — DAEG vs plain SGD (from
`results/noise_benchmark.csv`; no AdamW baseline is benchmarked in this
repo specifically — see `daeg-hybrid` for an Adam/DAEG_HYBRID comparison):

| Noise | SGD acc | DAEG_DEFAULT acc | DAEG_MASTER acc |
|---|---|---|---|
| 0.0 | 0.367 | 0.662 | 0.667 |
| 0.1 | 0.364 | 0.602 | 0.611 |
| 0.2 | 0.371 | 0.653 | 0.667 |
| 0.3 | 0.320 | 0.542 | 0.556 |
| 0.4 | 0.347 | 0.469 | 0.473 |
| 0.5 | 0.289 | 0.480 | 0.509 |

DAEG outperforms plain SGD on accuracy at every noise level tested.

Continuum active/passive balance (`results_multiseed_active.csv` vs
`results_multiseed_control.csv`, 5 seeds): consistent accuracy gains at
noise ≥ 0.4 (5/5 seeds, **+1.6 to +2.3pp mean**), mostly positive at
noise = 0.3 (4/5 seeds).

## Access
This software is proprietary.
Access is provided via API and licensing agreements.
For access and pricing: itorusat@gmail.com

## Status
Current status: Private beta / Benchmarking phase
Public API: Coming soon
PyPI package: Coming soon

✓ Validated: 44/44 tests passing
✓ Continuum confirmed: +1.6–2.3pp at noise 0.4–0.5
⏳ Large-scale benchmarks: in progress

## License
Copyright (c) 2026 Pavlov Kirill Leonidovich
All rights reserved. Proprietary software.
See LICENSE file for details.

---

## Core Concepts
- φ-Pi Engine: rhythmic gradient modulation
- 10-State Cognitive Machine
- Continuum: φ-harmonic active/passive balance
- Living Memory: φ-growth law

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
docs/        documentation index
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

## Running the benchmarks

```bash
python benchmarks/noise_benchmark.py      # accuracy & gradient stability vs label noise
python benchmarks/continual_benchmark.py  # catastrophic-forgetting reduction via Fisher
python benchmarks/scale_benchmark.py      # DAEGOptimizer vs FastDAEGEngine throughput
python benchmarks/run_all.py              # all three, results/ output
```

## API server

The REST API and Observatory dashboard can be self-hosted via Docker
Compose (`docker compose -f docker/docker-compose.yml up -d`).

API endpoint will be available upon release.
Contact itorusat@gmail.com for early access.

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
