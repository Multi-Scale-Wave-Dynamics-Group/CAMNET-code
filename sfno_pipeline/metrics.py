"""Metrics for validation and rollout scoring."""

from __future__ import annotations

import numpy as np
import torch


def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((prediction - target) ** 2)


def batch_rmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((prediction - target) ** 2))


def rollout_rmse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return RMSE with shape [channel, lead]."""
    error = prediction - target
    rmse = np.sqrt(np.nanmean(error ** 2, axis=(2, 3)))
    return rmse.T


def rollout_acc(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return anomaly correlation with shape [channel, lead]."""
    pred = prediction - np.nanmean(prediction, axis=(2, 3), keepdims=True)
    targ = target - np.nanmean(target, axis=(2, 3), keepdims=True)
    numerator = np.nansum(pred * targ, axis=(2, 3))
    denominator = np.sqrt(np.nansum(pred ** 2, axis=(2, 3)) * np.nansum(targ ** 2, axis=(2, 3)))
    acc = numerator / np.maximum(denominator, 1.0e-12)
    return acc.T
