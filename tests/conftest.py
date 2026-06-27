import numpy as np
import torch
import pytest


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(42)
    torch.manual_seed(42)


@pytest.fixture
def tiny_config():
    from daeg.configs import CONFIG_DEFAULT
    return CONFIG_DEFAULT


@pytest.fixture
def tiny_model():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
