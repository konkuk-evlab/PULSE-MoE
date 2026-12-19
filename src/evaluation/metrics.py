"""Metrics and causal filters shared by training, re-evaluation and analysis."""

from __future__ import annotations

import numpy as np


def post_process_predictions(
    predictions: np.ndarray,
    mode: str = "clip",
    window: int = 10,
    threshold_percent: float = 10.0,
) -> np.ndarray:
    """Clip against the previous corrected predictions of a single subject."""
    if mode != "clip" or window < 1 or not 0 <= threshold_percent <= 100:
        raise ValueError("Expected clip, a positive history length and a threshold in [0, 100]")
    result = np.array(predictions, dtype=np.float64, copy=True)
    for i in range(window, len(result)):
        mean = result[i-window:i].mean()
        margin = abs(mean) * threshold_percent / 100
        result[i] = np.clip(result[i], mean - margin, mean + margin)
    return result


def metric_sums(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float | int | None]:
    predictions = np.asarray(predictions, dtype="float64")
    targets = np.asarray(targets, dtype="float64")
    if predictions.size == 0:
        return {
            "mae": None,
            "rmse": None,
            "bias": None,
            "abs_error_sum": 0.0,
            "sq_error_sum": 0.0,
            "error_sum": 0.0,
            "n_predictions": 0,
        }

    errors = predictions - targets
    abs_error_sum = float(np.sum(np.abs(errors)))
    sq_error_sum = float(np.sum(errors * errors))
    error_sum = float(np.sum(errors))
    n_predictions = int(predictions.size)
    return {
        "mae": abs_error_sum / n_predictions,
        "rmse": float(np.sqrt(sq_error_sum / n_predictions)),
        "bias": error_sum / n_predictions,
        "abs_error_sum": abs_error_sum,
        "sq_error_sum": sq_error_sum,
        "error_sum": error_sum,
        "n_predictions": n_predictions,
    }


def compute_regression_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float | int | None]:
    metrics = metric_sums(predictions, targets)
    return {key: metrics[key] for key in ("mae", "rmse", "bias", "n_predictions")}
