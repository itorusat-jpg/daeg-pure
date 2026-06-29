import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import copy, torch, torch.nn as nn
from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT

def test_import():
    from daeg import DAEGOptimizer, CONFIG_DEFAULT
    assert DAEGOptimizer is not None

def test_modulate_gradient():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    x = torch.randn(4, 8)
    loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,)))
    loss.backward()
    probs = torch.softmax(model(x), dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            g = daeg.modulate_gradient(p.grad, probs, float(loss), 0.1, id(p))
            assert g is not None
            assert not torch.isnan(g).any()

def test_no_nan():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 50
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(4, 2)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    for step in range(20):
        x = torch.randn(8, 4)
        sgd.zero_grad()
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, torch.randint(0, 2, (8,)))
        loss.backward()
        probs = torch.softmax(logits, dim=1).mean(0).detach()
        for p in model.parameters():
            if p.grad is not None:
                p.grad = daeg.modulate_gradient(p.grad, probs, float(loss), step/50, id(p))
        sgd.step()
    for p in model.parameters():
        assert not torch.isnan(p).any()

def _run_one_step(daeg, model):
    x = torch.randn(4, 8)
    loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,)))
    loss.backward()
    probs = torch.softmax(model(x), dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            daeg.modulate_gradient(p.grad, probs, float(loss), 0.1, id(p))

def test_state_info_keys():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    _run_one_step(daeg, model)
    info = daeg.state_info
    for key in ('state', 'confidence', 'g_total', 'step'):
        assert key in info

def test_state_info_range():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    prev_step = daeg.state_info['step']
    for _ in range(3):
        _run_one_step(daeg, model)
        info = daeg.state_info
        assert 0.0 <= info['confidence'] <= 1.0
        assert info['step'] > prev_step
        prev_step = info['step']

def test_reset():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    _run_one_step(daeg, model)
    daeg.reset()
    assert daeg.state_info['step'] == 0
    assert daeg.state_manager.current_state == 'BALANCE'

def test_state_info_has_meta_tuner():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 50
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    for step in range(10):
        x = torch.randn(4, 8)
        sgd.zero_grad()
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, torch.randint(0, 4, (4,)))
        loss.backward()
        probs = torch.softmax(logits, dim=1).mean(0).detach()
        for p in model.parameters():
            if p.grad is not None:
                p.grad = daeg.modulate_gradient(
                    p.grad, probs, float(loss), step/50, id(p))
        sgd.step()
    info = daeg.state_info
    assert 'meta_tuner' in info
    mt = info['meta_tuner']
    for key in ['base_lr', 'eta', 'T_p', 'lambda_r', 'n_events', 'last_event']:
        assert key in mt, f"Ключ {key} отсутствует в meta_tuner"

def test_state_info_meta_tuner_values_valid():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 50
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(4, 2)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    for step in range(20):
        x = torch.randn(8, 4)
        sgd.zero_grad()
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, torch.randint(0, 2, (8,)))
        loss.backward()
        probs = torch.softmax(logits, dim=1).mean(0).detach()
        for p in model.parameters():
            if p.grad is not None:
                p.grad = daeg.modulate_gradient(
                    p.grad, probs, float(loss), step/50, id(p))
        sgd.step()
    mt = daeg.state_info['meta_tuner']
    assert 1e-6 <= mt['base_lr'] <= 1.0, f"base_lr вне диапазона: {mt['base_lr']}"
    assert 0.0 < mt['eta'] <= 5.0, f"eta вне диапазона: {mt['eta']}"
    assert mt['n_events'] >= 0
