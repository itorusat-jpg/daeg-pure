# DAEG PURE

Bio-mimetic gradient stabiliser built on the Golden Ratio φ — modulates gradients through a 10-state cognitive machine without an Adam dependency.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. See LICENSE.

## Install

```bash
pip install -e .
```

## Usage

Real example from `tests/test_pipeline.py` — the 13-stage
`DAEGOptimizer.modulate_gradient` pipeline wrapping a plain optimizer:

```python
import copy
import torch
from daeg import DAEGOptimizer, CONFIG_DEFAULT

cfg = copy.deepcopy(CONFIG_DEFAULT)
cfg["training"]["total_steps"] = total_steps
daeg = DAEGOptimizer(cfg)
sgd  = torch.optim.SGD(model.parameters(), lr=1e-2)

for step, (x, y) in enumerate(dataloader):
    sgd.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    probs = torch.softmax(logits, dim=1).mean(dim=0).detach()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = daeg.modulate_gradient(p.grad, probs, float(loss), step / total_steps, id(p))
    sgd.step()
```

## The pipeline

Each parameter gradient passes through 13 stages: Φ-Π oscillation engine →
dynamic logic membrane → 10-state cognitive machine (dwell-time hysteresis)
→ meta-auto-tuner → Fisher-protected auto-rubber damping → Bayesian
confidence → living-memory balance → anti-vanishing guard → clip to [−φ, φ]
→ PRIDE L2 bonus → Fisher consolidation penalty → momentum.

Two engines implement the same math: `daeg/_engine.py` (`DAEGPort`,
pure-numpy reference) and `daeg/_fast_engine.py` (`FastDAEGEngine`,
vectorised) — verified numerically identical in `tests/test_fast_engine.py`.

## Tests

```bash
pip install pytest torch numpy
python -m pytest tests/ -v
```

37/37 passing — covers the 13-stage pipeline integrity, state-machine
dwell/multiplier logic, Fisher consolidation, meta-tuner adjustment
bounds, continuum balance, and fast-vs-reference engine equivalence.

## Status

Experimental / research-stage. The core gradient-modulation math is
validated by the test suite above; no production API, client, or web
dashboard ships in this repo (that scaffolding was removed as unused —
see `daeg-hybrid` for an Adam-drop-in alternative with a smaller surface).

## Contact

itorusat@gmail.com
