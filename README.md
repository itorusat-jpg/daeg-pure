# DAEG PURE
φ-гармонический оптимизатор нейросетей. Уровень 1 — Механика.
Copyright 2026 Павлов Кирилл Леонидович

## Использование
```python
from daeg import DAEGOptimizer, CONFIG_DEFAULT
import copy, torch

cfg = copy.deepcopy(CONFIG_DEFAULT)
cfg['training']['total_steps'] = 5000
daeg = DAEGOptimizer(cfg)
sgd  = torch.optim.SGD(model.parameters(), lr=1e-2)

for x, y in dataloader:
    sgd.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    probs = torch.softmax(logits, dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = daeg.modulate_gradient(p.grad, probs, float(loss), step/total, id(p))
    sgd.step()
```

## Тесты
```bash
pip install pytest torch numpy
pytest tests/
```
