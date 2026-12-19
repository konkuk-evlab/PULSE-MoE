"""Shared training and evaluation steps for PPG-DaLiA."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..evaluation.metrics import compute_regression_metrics, post_process_predictions
from ..models import PulseMoE
from .losses import hr_moe_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(config: dict) -> PulseMoE:
    return PulseMoE(
        num_experts=config["num_experts"],
        top_k=config["top_k"],
        tcn_channels=tuple(config["tcn_channels"]),
        kernel_size=config["kernel_size"],
        dilation=config["dilation"],
        tcn_dropout=config["tcn_dropout"],
        attn_heads=config["attn_heads"],
        router_hidden_dim=config["router_hidden_dim"],
        hr_hidden_dim=config["hr_hidden_dim"],
    )


def maybe_limit_batches(max_batches: int | None, batch_index: int) -> bool:
    return max_batches is not None and max_batches > 0 and batch_index >= max_batches


def target_for_loss(hr_pred: torch.Tensor, hr_true: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "all":
        return hr_pred, hr_true
    if mode == "last":
        return hr_pred[:, -1], hr_true[:, -1]
    raise ValueError("loss_target must be one of: all, last")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_balance: float,
    loss_type: str,
    loss_target: str,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "hr_loss": 0.0, "balance_loss": 0.0}
    n = 0

    for batch_index, batch in enumerate(loader):
        if maybe_limit_batches(max_batches, batch_index):
            break

        ppg = batch["ppg"].to(device)
        acc = batch["acc"].to(device)
        hr_true = batch["hr"].to(device)

        optimizer.zero_grad(set_to_none=True)
        hr_pred, aux = model(ppg, acc)
        pred_loss, true_loss = target_for_loss(hr_pred, hr_true, loss_target)
        loss, loss_dict = hr_moe_loss(
            hr_pred=pred_loss,
            hr_true=true_loss,
            aux=aux,
            lambda_balance=lambda_balance,
            loss_type=loss_type,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = int(ppg.size(0))
        totals["loss"] += float(loss_dict["total_loss"].item()) * batch_size
        totals["hr_loss"] += float(loss_dict["hr_loss"].item()) * batch_size
        totals["balance_loss"] += float(loss_dict["balance_loss"].item()) * batch_size
        n += batch_size

    return {key: value / max(n, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    sampling_rate: float,
    max_batches: int | None = None,
    post_process_mode: str = "clip",
    post_window: int = 10,
    post_threshold_percent: float = 10.0,
    include_routing: bool = False,
) -> tuple[dict[str, float | int | None | bool | str], list[dict[str, float | int | str]]]:
    model.eval()
    predictions: list[float] = []
    targets: list[float] = []
    metadata: list[dict[str, float | int]] = []
    skipped_nonfinite = 0

    for batch_index, batch in enumerate(loader):
        if maybe_limit_batches(max_batches, batch_index):
            break

        ppg = batch["ppg"].to(device)
        acc = batch["acc"].to(device)
        hr_true = batch["hr"].to(device)
        if include_routing:
            hr_pred, aux = model(ppg, acc)
            gates = aux["gates"][:, -1].cpu().numpy()
            selected = aux["selected_experts"][:, -1].cpu().numpy()
        else:
            hr_pred = model(ppg, acc, return_aux=False)

        pred_last = hr_pred[:, -1].detach().cpu().numpy()
        true_last = hr_true[:, -1].detach().cpu().numpy()
        subject = batch["subject"].detach().cpu().numpy()
        segment_index = batch["segment_index"].detach().cpu().numpy()
        start_sample = batch["start_sample"].detach().cpu().numpy()

        samples = zip(pred_last, true_last, subject, segment_index, start_sample)
        for i, (pred, true, subj, segment, start) in enumerate(samples):
            if not np.isfinite(pred) or not np.isfinite(true):
                skipped_nonfinite += 1
                continue
            predictions.append(float(pred))
            targets.append(float(true))
            metadata.append(
                {
                    "subject": int(subj),
                    "segment_index": int(segment),
                    "start_sample": int(start),
                    "start_seconds": float(start) / float(sampling_rate),
                }
            )

            if include_routing:
                gate = gates[i]
                # A selected weight can underflow to zero. Keep the router's original order.
                for rank, index in enumerate(selected[i], start=1):
                    metadata[-1][f"top{rank}_expert"] = int(index)
                    metadata[-1][f"top{rank}_weight"] = float(gate[index])
                metadata[-1].update({f"gate_{j}": float(value) for j, value in enumerate(gate)})

    raw_predictions = np.asarray(predictions, dtype="float64")
    target_values = np.asarray(targets, dtype="float64")
    # Reset the clipping history at every validation or test subject boundary.
    final_predictions = raw_predictions.copy()
    subject_ids = np.array([row["subject"] for row in metadata])
    for subject_id in np.unique(subject_ids):
        mask = subject_ids == subject_id
        final_predictions[mask] = post_process_predictions(
            raw_predictions[mask], mode=post_process_mode, window=post_window,
            threshold_percent=post_threshold_percent,
        )

    metrics = compute_regression_metrics(final_predictions, target_values)
    raw_metrics = compute_regression_metrics(raw_predictions, target_values)
    metrics.update(
        {
            "raw_mae": raw_metrics["mae"],
            "raw_rmse": raw_metrics["rmse"],
            "raw_bias": raw_metrics["bias"],
            "post_mae": metrics["mae"],
            "post_rmse": metrics["rmse"],
            "post_bias": metrics["bias"],
            "post_processed": True,
            "post_process_mode": post_process_mode,
            "n_skipped_nonfinite": int(skipped_nonfinite),
        }
    )

    rows: list[dict[str, float | int | str]] = []
    for meta, raw_pred, pred, target in zip(metadata, raw_predictions, final_predictions, target_values):
        rows.append(
            {
                **meta,
                "target_hr": float(target),
                "pred_hr_raw": float(raw_pred),
                "pred_hr": float(pred),
                "post_processed": 1,
                "post_process_mode": post_process_mode,
            }
        )
    return metrics, rows


def write_predictions(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No finite predictions for {path}")
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
