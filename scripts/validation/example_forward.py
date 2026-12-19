#!/usr/bin/env python3
"""Check the default network, routing and gradients without a dataset."""

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import PulseMoE
from src.training.losses import hr_moe_loss


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = PulseMoE()
    encoder = model.encoder
    assert len(encoder) == 3
    for block, width, pool in zip(encoder, (32, 48, 64), (4, 2, 2)):
        assert len(block) == 8
        for i in range(0, 6, 2):
            conv, relu = block[i], block[i + 1]
            assert isinstance(conv, nn.Conv1d) and conv.out_channels == width
            assert conv.kernel_size == (5,) and conv.dilation == (2,)
            assert isinstance(relu, nn.ReLU)
        assert isinstance(block[6], nn.AvgPool1d) and block[6].kernel_size == (pool,)
        assert isinstance(block[7], nn.Dropout) and block[7].p == 0.5
    assert len(model.experts) == 3
    for expert in model.experts:
        assert expert.attention.num_heads == 4 and expert.attention.head_dim == 16
        assert isinstance(expert.norm, nn.LayerNorm)
    assert [layer.out_features for layer in model.router.mlp if isinstance(layer, nn.Linear)] == [64, 3]
    assert [layer.out_features for layer in model.hr_head if isinstance(layer, nn.Linear)] == [32, 1]

    ppg = torch.randn(4, 1, 256)
    acc = torch.randn(4, 3, 256)
    hr, aux = model(ppg, acc)
    gates = aux["gates"]
    assert hr.shape == (4,) and gates.shape == (4, 1, 3)
    assert aux["fused_feature"].shape == (4, 1, 16, 64)
    assert (gates.count_nonzero(dim=-1) == 2).all()
    torch.testing.assert_close(gates.sum(dim=-1), torch.ones(4, 1))
    logits, indices = aux["router_logits"].topk(2, dim=-1)
    torch.testing.assert_close(aux["selected_experts"], indices)
    torch.testing.assert_close(gates.gather(-1, indices), logits.softmax(dim=-1))
    loss, _ = hr_moe_loss(hr, torch.full_like(hr, 80.0), aux)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # In evaluation mode, grouping windows must not change the predictions.
    model.eval()
    with torch.no_grad():
        grouped = model(ppg.view(2, 2, 1, 256), acc.view(2, 2, 3, 256), return_aux=False)
        single = model(ppg, acc, return_aux=False)
        torch.testing.assert_close(grouped, single.reshape(2, 2))

        # Even if the second weight underflows, its index must survive export.
        model.router.mlp[-1].weight.zero_()
        model.router.mlp[-1].bias.copy_(torch.tensor([-200.0, 0.0, -150.0]))
        _, extreme = model(ppg, acc)
        expected = torch.tensor([1, 2]).expand(4, 1, 2)
        torch.testing.assert_close(extreme["selected_experts"], expected)

    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"HR {tuple(hr.shape)}, gates {tuple(gates.shape)}, fused {tuple(aux['fused_feature'].shape)}")
    print("Passed architecture, Top-2 routing, gradient and window independence checks.")


if __name__ == "__main__":
    main()
