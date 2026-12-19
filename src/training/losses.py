"""Heart rate regression and expert load balancing losses."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def moe_load_balancing_loss(gates: torch.Tensor) -> torch.Tensor:
    """
    Simple expert usage balancing loss.

    gates can be [B, S, E] or [N, E].
    The loss encourages the mean gate probability across the batch to be uniform.
    """
    if gates.dim() == 3:
        gates = gates.reshape(-1, gates.size(-1))
    elif gates.dim() != 2:
        raise ValueError("gates must be [B,S,E] or [N,E]")

    importance = gates.mean(dim=0)
    target = torch.full_like(importance, 1.0 / gates.size(-1))
    return F.mse_loss(importance, target)


def hr_moe_loss(
    hr_pred: torch.Tensor,
    hr_true: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    lambda_balance: float = 0.01,
    loss_type: str = "mae",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Combined HR regression loss + MoE balancing loss.

    hr_pred: [B, S] or [B]
    hr_true: [B, S] or [B]
    aux: output dictionary from model
    """
    if loss_type == "mae":
        hr_loss = F.l1_loss(hr_pred, hr_true)
    elif loss_type == "mse":
        hr_loss = F.mse_loss(hr_pred, hr_true)
    elif loss_type == "huber":
        hr_loss = F.smooth_l1_loss(hr_pred, hr_true)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    balance_loss = moe_load_balancing_loss(aux["gates"])
    total_loss = hr_loss + lambda_balance * balance_loss

    loss_dict = {
        "total_loss": total_loss.detach(),
        "hr_loss": hr_loss.detach(),
        "balance_loss": balance_loss.detach(),
    }
    return total_loss, loss_dict
