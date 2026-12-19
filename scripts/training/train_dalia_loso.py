#!/usr/bin/env python3
"""Train Modified PULSE Top-2 MoE on PPG-DaLiA with LOSO splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dalia import (
    DaliaSequenceDataset,
    discover_subjects,
    expand_subjects,
    load_dalia_arrays,
    make_sequence_starts,
    split_subjects,
    fit_statistics,
)
from src.training.engine import build_model, evaluate, set_seed, train_one_epoch, write_predictions


def parse_channels(value: str) -> tuple[int, int, int]:
    parts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--tcn-channels must look like 32,48,64")
    return (parts[0], parts[1], parts[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "PPG_FieldStudy")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--run-name", type=str, default="PulseMoE")
    parser.add_argument("--subjects", type=str, default="all")
    parser.add_argument("--test-subjects", type=str, default="all")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=1)
    parser.add_argument("--sampling-rate", type=float, default=32.0)
    parser.add_argument("--window-seconds", type=float, default=8.0)
    parser.add_argument("--stride-seconds", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--post-process-mode", choices=("clip",), default="clip")
    parser.add_argument("--post-window", type=int, default=10)
    parser.add_argument("--post-threshold-percent", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambda-balance", type=float, default=0.01)
    parser.add_argument("--loss-type", choices=("mae", "mse", "huber"), default="mae")
    parser.add_argument("--loss-target", choices=("all", "last"), default="all")
    parser.add_argument("--num-experts", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--tcn-channels", type=parse_channels, default=(32, 48, 64))
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--dilation", type=int, default=2)
    parser.add_argument("--tcn-dropout", type=float, default=0.5)
    parser.add_argument("--attn-heads", type=int, default=4)
    parser.add_argument("--router-hidden-dim", type=int, default=64)
    parser.add_argument("--hr-hidden-dim", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.seq_len < 1:
        parser.error("--epochs and --seq-len must be positive")
    if args.patience < 1 or (args.sampling_rate, args.window_seconds, args.stride_seconds) != (32, 8, 2):
        parser.error("Use positive patience and 32 Hz, 8 s windows, 2 s stride")
    set_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    available_subjects = discover_subjects(args.data_dir)
    subjects = expand_subjects(args.subjects, available_subjects)
    test_subjects = expand_subjects(args.test_subjects, subjects)
    if len(subjects) < 3 or not test_subjects:
        parser.error("LOSO requires at least three subjects and one test subject")
    arrays = load_dalia_arrays(
        data_dir=args.data_dir,
        subjects=subjects,
        sampling_rate=args.sampling_rate,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
    )

    config_path = args.output_dir / args.run_name / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["data_dir"] = str(config["data_dir"])
    config["output_dir"] = str(config["output_dir"])
    config["tcn_channels"] = list(config["tcn_channels"])
    config["subjects"] = subjects
    config["test_subjects"] = test_subjects
    with config_path.open("w") as f:
        json.dump(config, f, indent=2)

    fold_metrics: list[dict[str, float]] = []
    max_train_batches = args.max_train_batches if args.max_train_batches > 0 else None
    max_eval_batches = args.max_eval_batches if args.max_eval_batches > 0 else None

    for test_subject in test_subjects:
        fold_dir = args.output_dir / args.run_name / f"S{test_subject}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_subjects, val_subjects = split_subjects(subjects, test_subject)
        stats = fit_statistics(arrays, train_subjects)
        split = {"train": train_subjects, "validation": val_subjects, "test": test_subject, "stats": stats}
        (fold_dir / "split.json").write_text(json.dumps(split, indent=2))
        train_starts = make_sequence_starts(arrays, train_subjects, args.seq_len)
        val_starts = make_sequence_starts(arrays, val_subjects, args.seq_len)
        test_starts = make_sequence_starts(arrays, [test_subject], args.seq_len)

        if not train_starts.size or not val_starts.size or not test_starts.size:
            raise ValueError(f"S{test_subject}: insufficient windows for train/validation/test splits")

        train_loader = DataLoader(
            DaliaSequenceDataset(arrays, train_starts, args.seq_len, stats),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=False,
        )
        val_loader = DataLoader(
            DaliaSequenceDataset(arrays, val_starts, args.seq_len, stats),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )
        test_loader = DataLoader(
            DaliaSequenceDataset(arrays, test_starts, args.seq_len, stats),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

        model = build_model(config).to(device)
        # Start in BPM units to avoid saturating the router while learning the HR offset.
        # Only training windows from this fold contribute to the initial bias.
        train_hr = arrays.y[train_starts + args.seq_len - 1, 0]
        torch.nn.init.constant_(model.hr_head[-1].bias, float(np.mean(train_hr)))
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_mae = None
        best_epoch = 0
        history = []

        for epoch in range(1, args.epochs + 1):
            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
                lambda_balance=args.lambda_balance,
                loss_type=args.loss_type,
                loss_target=args.loss_target,
                max_batches=max_train_batches,
            )
            val_metrics, _ = evaluate(
                model,
                val_loader,
                device,
                sampling_rate=args.sampling_rate,
                max_batches=max_eval_batches,
            )
            history_row = {"epoch": epoch, **train_metrics, "val_mae": val_metrics["mae"]}
            history.append(history_row)
            print(
                f"S{test_subject} epoch {epoch:03d} "
                f"loss={train_metrics['loss']:.4f} "
                f"hr={train_metrics['hr_loss']:.4f} "
                f"balance={train_metrics['balance_loss']:.6f} "
                f"val_mae={val_metrics['mae']}"
            )

            val_mae = val_metrics["mae"]
            if val_mae is not None and (best_mae is None or val_mae < best_mae):
                best_mae = float(val_mae)
                best_epoch = int(epoch)
                torch.save(model.state_dict(), fold_dir / "best_model.pt")
            elif epoch - best_epoch >= args.patience:
                break

        if best_mae is None:
            raise RuntimeError(f"S{test_subject}: no valid validation score")
        model.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=device, weights_only=True))

        test_metrics, prediction_rows = evaluate(
            model,
            test_loader,
            device,
            sampling_rate=args.sampling_rate,
            max_batches=None,
            post_process_mode=args.post_process_mode,
            post_window=args.post_window,
            post_threshold_percent=args.post_threshold_percent,
        )
        test_metrics.update(
            {
                "subject": int(test_subject),
                "best_epoch": int(best_epoch),
                "train_sequences": int(train_starts.shape[0]),
                "val_sequences": int(val_starts.shape[0]),
                "test_sequences": int(test_starts.shape[0]),
            }
        )
        fold_metrics.append(test_metrics)

        with (fold_dir / "history.json").open("w") as f:
            json.dump(history, f, indent=2)
        with (fold_dir / "metrics.json").open("w") as f:
            json.dump(test_metrics, f, indent=2)
        write_predictions(fold_dir / "predictions.csv", prediction_rows)

    valid_mae = [m["mae"] for m in fold_metrics if m["mae"] is not None]
    valid_rmse = [m["rmse"] for m in fold_metrics if m["rmse"] is not None]
    valid_raw_mae = [m["raw_mae"] for m in fold_metrics if m["raw_mae"] is not None]
    valid_raw_rmse = [m["raw_rmse"] for m in fold_metrics if m["raw_rmse"] is not None]
    valid_post_mae = [m["post_mae"] for m in fold_metrics if m["post_mae"] is not None]
    valid_post_rmse = [m["post_rmse"] for m in fold_metrics if m["post_rmse"] is not None]
    aggregate = {
        "folds": fold_metrics,
        "mean_mae": float(np.mean(valid_mae)) if valid_mae else None,
        "mean_rmse": float(np.mean(valid_rmse)) if valid_rmse else None,
        "mean_raw_mae": float(np.mean(valid_raw_mae)) if valid_raw_mae else None,
        "mean_raw_rmse": float(np.mean(valid_raw_rmse)) if valid_raw_rmse else None,
        "mean_post_mae": float(np.mean(valid_post_mae)) if valid_post_mae else None,
        "mean_post_rmse": float(np.mean(valid_post_rmse)) if valid_post_rmse else None,
        "post_processed": True,
        "post_process_mode": args.post_process_mode,
        "total_predictions": int(sum(m["n_predictions"] for m in fold_metrics)),
    }
    with (args.output_dir / args.run_name / "aggregate_metrics.json").open("w") as f:
        json.dump(aggregate, f, indent=2)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
