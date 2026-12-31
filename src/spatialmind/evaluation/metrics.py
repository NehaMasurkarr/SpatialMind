from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from spatialmind.spatial_reasoning.geometry import center_distance
from spatialmind.types import SceneObject


def depth_metrics(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Depth error over pixels where the ground truth is valid.

    mae and rmse are in meters. abs_rel is the mean error relative to the true depth, and
    delta1 is the share of pixels within 25% of the truth. bias is the median of predicted
    divided by true depth, so 1.1 means depth is typically 10% too far.
    """
    if predicted.shape != target.shape:
        raise ValueError(f"shape mismatch: {predicted.shape} and {target.shape}")
    valid = target > 0
    if not valid.any():
        raise ValueError("ground truth has no valid depth")
    guess = np.maximum(predicted[valid].astype(np.float64), 1e-3)
    truth = target[valid].astype(np.float64)
    error = np.abs(guess - truth)
    ratio = np.maximum(guess / truth, truth / guess)
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "abs_rel": float((error / truth).mean()),
        "delta1": float((ratio < 1.25).mean()),
        "bias": float(np.median(guess / truth)),
    }


def fit_depth_scale(biases: Sequence[float]) -> float:
    """One factor that removes the typical depth bias, given each image's bias."""
    if not biases:
        raise ValueError("no images to fit")
    return float(1 / np.median(biases))


def distance_errors(
    predicted: Sequence[SceneObject], target: Sequence[SceneObject]
) -> list[tuple[float, float]]:
    """(true, predicted) distance for each pair of objects present in both scenes."""
    guesses = {item.box_2d: item for item in predicted}
    shared = [(item, guesses[item.box_2d]) for item in target if item.box_2d in guesses]
    return [
        (center_distance(a_true, b_true), center_distance(a_guess, b_guess))
        for (a_true, a_guess), (b_true, b_guess) in combinations(shared, 2)
    ]


def summarize_distances(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    if not pairs:
        raise ValueError("no object pairs to evaluate")
    truth, guess = np.array(pairs, dtype=np.float64).T
    error = np.abs(guess - truth)
    relative = error / np.maximum(truth, 0.1)
    return {
        "pairs": float(len(pairs)),
        "mean_abs_error_m": float(error.mean()),
        "median_abs_error_m": float(np.median(error)),
        "median_rel_error": float(np.median(relative)),
    }


def average(records: Sequence[dict[str, float]]) -> dict[str, float]:
    if not records:
        raise ValueError("no records to average")
    return {key: float(np.mean([record[key] for record in records])) for key in records[0]}
