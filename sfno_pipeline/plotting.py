"""Plotting helpers for saved compact-SFNO outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def resolve_channels(channel_names: list[str], requested: list[str]) -> list[tuple[int, str]]:
    resolved = []
    for channel in requested:
        try:
            idx = int(channel)
            name = channel_names[idx]
        except ValueError:
            idx = channel_names.index(channel)
            name = channel
        resolved.append((idx, name))
    return resolved


def color_limits(*arrays: np.ndarray, symmetric: bool = True) -> tuple[float, float]:
    data = np.concatenate([np.ravel(array) for array in arrays])
    data = data[np.isfinite(data)]
    if data.size == 0:
        raise ValueError("No finite values available for color limits.")
    vmin = float(np.nanmin(data))
    vmax = float(np.nanmax(data))
    if symmetric and vmin < 0.0 < vmax:
        bound = max(abs(vmin), abs(vmax))
        return -bound, bound
    return vmin, vmax


def plot_prediction_target_maps(
    prediction_path: str | Path,
    target_path: str | Path,
    channel_names: list[str],
    requested_channels: list[str],
    leads: list[int],
    out_dir: str | Path,
    cmap: str = "RdBu_r",
    dpi: int = 180,
) -> None:
    prediction = np.load(prediction_path)
    target = np.load(target_path)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction shape {prediction.shape} != target shape {target.shape}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    channels = resolve_channels(channel_names, requested_channels)
    for channel_idx, channel_name in channels:
        pred_maps = prediction[leads, channel_idx]
        targ_maps = target[leads, channel_idx]
        vmin, vmax = color_limits(pred_maps, targ_maps)
        fig, axes = plt.subplots(2, len(leads), figsize=(3.2 * len(leads), 5.4), squeeze=False)
        for col, lead in enumerate(leads):
            axes[0, col].imshow(pred_maps[col], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            im = axes[1, col].imshow(targ_maps[col], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            axes[0, col].set_title(f"lead {lead}")
            axes[0, col].set_ylabel("prediction")
            axes[1, col].set_ylabel("target")
            axes[0, col].set_xticks([])
            axes[0, col].set_yticks([])
            axes[1, col].set_xticks([])
            axes[1, col].set_yticks([])
        fig.suptitle(channel_name)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75)
        fig.savefig(out / f"comparison_{channel_name}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def plot_metric_curves(
    metric_path: str | Path | None,
    channel_names: list[str],
    requested_channels: list[str],
    metric_name: str,
    out_dir: str | Path,
    dpi: int = 180,
) -> None:
    if metric_path is None:
        return
    path = Path(metric_path)
    if not path.exists():
        return
    curves = np.load(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    channels = resolve_channels(channel_names, requested_channels)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for channel_idx, channel_name in channels:
        if channel_idx < curves.shape[0]:
            ax.plot(curves[channel_idx], label=channel_name)
    ax.set_xlabel("lead")
    ax.set_ylabel(metric_name.upper())
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(out / f"{metric_name}_curves.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
