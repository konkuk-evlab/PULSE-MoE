#!/usr/bin/env python3
"""Run a dataset-free training example with the same optimizer and loss as LOSO."""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import PulseMoE
from src.training.engine import set_seed, train_one_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    set_seed(42)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    # Each item has one window. Replace the list with a Dataset for other signals.
    samples = [
        {"ppg": torch.randn(1, 1, 256), "acc": torch.randn(1, 3, 256), "hr": torch.randn(1) * 10 + 80}
        for _ in range(64)
    ]
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True)
    model = PulseMoE().to(device)
    train_hr = torch.cat([item["hr"] for item in samples])
    torch.nn.init.constant_(model.hr_head[-1].bias, train_hr.mean().item())
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(
            model, loader, optimizer, device, lambda_balance=0.01, loss_type="mae", loss_target="all"
        )
        print(f"Synthetic epoch {epoch} | loss={metrics['loss']:.4f} | balance={metrics['balance_loss']:.6f}")


if __name__ == "__main__":
    main()
