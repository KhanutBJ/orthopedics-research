import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import UNet3D  # noqa: E402


def test_output_shape_and_channels():
    net = UNet3D(cin=2, cout=2, base=4)
    y = net(torch.zeros(1, 2, 32, 32, 32))
    assert y.shape == (1, 2, 32, 32, 32)


def test_parameter_count_of_reported_model():
    net = UNet3D(cin=2, cout=2, base=24)
    n = sum(p.numel() for p in net.parameters())
    assert round(n / 1e6, 1) == 12.7
