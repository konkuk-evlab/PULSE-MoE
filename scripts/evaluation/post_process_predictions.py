#!/usr/bin/env python3
"""Recompute Pulse-MoE metrics from saved predictions with causal post-processing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metric_sums, post_process_predictions


def read_prediction_file(path: Path, prediction_column: str) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []

    if prediction_column == "auto":
        columns = set(rows[0].keys())
        if "pred_hr_raw" in columns:
            prediction_column = "pred_hr_raw"
        else:
            prediction_column = "pred_hr"

    required_columns = {"subject", "target_hr", prediction_column}
    missing = required_columns.difference(rows[0].keys())
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    for row in rows:
        row["_prediction_column"] = prediction_column
    return rows


def numeric_sort_key(row: dict[str, str]) -> tuple[int, int, int]:
    segment = int(float(row.get("segment_index", 0) or 0))
    start = int(float(row.get("start_sample", 0) or 0))
    return int(float(row["subject"])), segment, start


def evaluate_rows(
    rows: Iterable[dict[str, str]],
    window: int,
    threshold_percent: float,
) -> list[dict[str, float | int | str | None]]:
    by_subject: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_subject[int(float(row["subject"]))].append(row)

    folds: list[dict[str, float | int | str | None]] = []
    for subject, subject_rows in sorted(by_subject.items()):
        ordered_rows = sorted(subject_rows, key=numeric_sort_key)
        prediction_column = ordered_rows[0]["_prediction_column"]
        raw_predictions = np.asarray([float(row[prediction_column]) for row in ordered_rows], dtype="float64")
        targets = np.asarray([float(row["target_hr"]) for row in ordered_rows], dtype="float64")

        finite_mask = np.isfinite(raw_predictions) & np.isfinite(targets)
        raw_predictions = raw_predictions[finite_mask]
        targets = targets[finite_mask]

        raw_metrics = metric_sums(raw_predictions, targets)
        fold: dict[str, float | int | str | None] = {
            "subject": int(subject),
            "prediction_column": prediction_column,
            "raw_mae": raw_metrics["mae"],
            "raw_rmse": raw_metrics["rmse"],
            "raw_bias": raw_metrics["bias"],
            "n_predictions": raw_metrics["n_predictions"],
        }
        processed = post_process_predictions(raw_predictions, window=window, threshold_percent=threshold_percent)
        metrics = metric_sums(processed, targets)
        for key in ("mae", "rmse", "bias", "abs_error_sum", "sq_error_sum", "error_sum"):
            fold[f"clip_{key}"] = metrics[key]

        fold["raw_abs_error_sum"] = raw_metrics["abs_error_sum"]
        fold["raw_sq_error_sum"] = raw_metrics["sq_error_sum"]
        fold["raw_error_sum"] = raw_metrics["error_sum"]
        folds.append(fold)
    return folds


def aggregate_folds(
    folds: list[dict[str, float | int | str | None]],
) -> dict[str, float | int | list[dict[str, float | int | str | None]] | None]:
    total_predictions = int(sum(int(fold["n_predictions"]) for fold in folds))
    aggregate: dict[str, float | int | list[dict[str, float | int | str | None]] | None] = {
        "folds": folds,
        "total_predictions": total_predictions,
        "mean_raw_mae": None,
        "mean_raw_rmse": None,
        "overall_raw_mae": None,
        "overall_raw_rmse": None,
    }
    if not folds or total_predictions == 0:
        return aggregate

    aggregate["mean_raw_mae"] = float(np.mean([fold["raw_mae"] for fold in folds if fold["raw_mae"] is not None]))
    aggregate["mean_raw_rmse"] = float(np.mean([fold["raw_rmse"] for fold in folds if fold["raw_rmse"] is not None]))
    aggregate["overall_raw_mae"] = float(sum(float(fold["raw_abs_error_sum"]) for fold in folds) / total_predictions)
    aggregate["overall_raw_rmse"] = float(
        np.sqrt(sum(float(fold["raw_sq_error_sum"]) for fold in folds) / total_predictions)
    )

    mode_mae = [fold["clip_mae"] for fold in folds if fold["clip_mae"] is not None]
    mode_rmse = [fold["clip_rmse"] for fold in folds if fold["clip_rmse"] is not None]
    aggregate["mean_clip_mae"] = float(np.mean(mode_mae)) if mode_mae else None
    aggregate["mean_clip_rmse"] = float(np.mean(mode_rmse)) if mode_rmse else None
    aggregate["overall_clip_mae"] = float(
        sum(float(fold["clip_abs_error_sum"]) for fold in folds) / total_predictions
    )
    aggregate["overall_clip_rmse"] = float(
        np.sqrt(sum(float(fold["clip_sq_error_sum"]) for fold in folds) / total_predictions)
    )
    return aggregate


def discover_prediction_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.glob("S*/predictions.csv")))
        else:
            raise FileNotFoundError(path)
    return sorted(dict.fromkeys(files))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply causal post-processing to saved Pulse-MoE predictions.")
    parser.add_argument("paths", type=Path, nargs="+", help="Run directories or predictions.csv files.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--prediction-column", default="auto", help="Use 'auto', 'pred_hr', or 'pred_hr_raw'.")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--threshold-percent", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = discover_prediction_files(args.paths)
    if not files:
        raise FileNotFoundError("No predictions.csv files found.")

    all_folds: list[dict[str, float | int | str | None]] = []
    for file_path in files:
        rows = read_prediction_file(file_path, prediction_column=args.prediction_column)
        folds = evaluate_rows(
            rows,
            window=args.window,
            threshold_percent=args.threshold_percent,
        )
        for fold in folds:
            fold["source"] = str(file_path)
        all_folds.extend(folds)

    summary = aggregate_folds(all_folds)
    summary["window"] = int(args.window)
    summary["threshold_percent"] = float(args.threshold_percent)

    text = json.dumps(summary, indent=2)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n")


if __name__ == "__main__":
    main()
