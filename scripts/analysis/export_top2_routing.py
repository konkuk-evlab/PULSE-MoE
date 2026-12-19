#!/usr/bin/env python3
"""Re-evaluate saved Pulse-MoE checkpoints and append Top-2 routing to predictions.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dalia import DaliaSequenceDataset, load_dalia_arrays, make_sequence_starts
from src.training.engine import build_model, evaluate, set_seed, write_predictions


def load_existing(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    with (args.run_dir / "config.json").open() as f:
        config = json.load(f)
    if config["top_k"] != 2:
        parser.error("Top-2 export requires a run trained with --top-k 2")
    set_seed(config["seed"])
    device = torch.device(args.device)
    arrays = load_dalia_arrays(
        data_dir=args.data_dir,
        subjects=config["test_subjects"],
        sampling_rate=config["sampling_rate"],
        window_seconds=config["window_seconds"],
        stride_seconds=config["stride_seconds"],
    )

    total_abs_error = 0.0
    total_count = 0
    fold_metrics = []
    for subject in config["test_subjects"]:
        fold_dir = args.run_dir / f"S{subject}"
        stats = json.loads((fold_dir / "split.json").read_text())["stats"]
        prediction_path = fold_dir / "predictions.csv"
        old_rows = load_existing(prediction_path)
        starts = make_sequence_starts(arrays, [subject], config["seq_len"])
        loader = DataLoader(
            DaliaSequenceDataset(arrays, starts, config["seq_len"], stats),
            batch_size=args.batch_size or config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
        )
        model = build_model(config).to(device)
        model.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=device, weights_only=True))
        metrics, rows = evaluate(
            model,
            loader,
            device,
            sampling_rate=config["sampling_rate"],
            post_process_mode=config["post_process_mode"],
            post_window=config["post_window"],
            post_threshold_percent=config["post_threshold_percent"],
            include_routing=True,
        )

        old_raw = np.asarray([float(row["pred_hr_raw"]) for row in old_rows])
        new_raw = np.asarray([float(row["pred_hr_raw"]) for row in rows])
        if old_raw.shape != new_raw.shape or not np.allclose(old_raw, new_raw, atol=args.tolerance, rtol=0):
            difference = float(np.max(np.abs(old_raw - new_raw))) if old_raw.shape == new_raw.shape else float("inf")
            raise RuntimeError(f"S{subject}: prediction mismatch; max absolute difference={difference}")

        write_predictions(prediction_path, rows)
        total_abs_error += sum(abs(row["pred_hr"] - row["target_hr"]) for row in rows)
        total_count += len(rows)
        weights = [float(np.mean([row[f"gate_{i}"] for row in rows])) for i in range(config["num_experts"])]
        fold_metrics.append({"subject": int(subject), "mean_gate_weights": weights, **metrics})
        print(f"S{subject}: MAE={metrics['mae']:.6f}, rows={len(rows)}")

    macro_mae = float(np.mean([row["mae"] for row in fold_metrics]))
    micro_mae = total_abs_error / total_count
    summary = {"macro_mae": macro_mae, "micro_mae": micro_mae, "n_predictions": total_count, "folds": fold_metrics}
    summary["mean_gate_weights"] = np.mean([m["mean_gate_weights"] for m in fold_metrics], axis=0).tolist()
    with (args.run_dir / "routing_eval_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Macro MAE={macro_mae:.6f}; Micro MAE={micro_mae:.6f}; N={total_count}")


if __name__ == "__main__":
    main()
