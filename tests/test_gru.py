"""The D1/D2 GRU sees no future step: its output at step t is unchanged when steps after t change."""
import torch

from conftest import load_defs

GRUNet = load_defs("s26_dl_models.py", ["GRUNet"])["GRUNet"]


def test_no_future_leak():
    torch.manual_seed(0)
    m = GRUNet(3, 8, 0.0).eval()
    x = torch.randn(5, 8, 3)
    t = torch.tensor([0, 2, 3, 5, 6])
    y0 = m(x, t)
    for i, ti in enumerate(t.tolist()):
        x[i, ti + 1:] = torch.randn(8 - ti - 1, 3)
    assert torch.allclose(y0, m(x, t))


def test_past_steps_do_matter():
    torch.manual_seed(0)
    m = GRUNet(3, 8, 0.0).eval()
    x = torch.randn(2, 8, 3)
    t = torch.tensor([4, 4])
    y0 = m(x, t)
    x[:, :4] = torch.randn(2, 4, 3)
    assert not torch.allclose(y0, m(x, t))
