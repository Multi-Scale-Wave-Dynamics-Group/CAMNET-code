"""HDF5 data loading for the independent SFNO pipeline."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def discover_hdf5_files(path: str | Path) -> list[Path]:
    root = Path(path).expanduser()
    if root.is_file():
        return [root]
    patterns = ("*.h5", "*.hdf5", "*.hdf")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(root.glob(pattern)))
    if not files:
        raise FileNotFoundError(f"No HDF5 files found under {root}")
    return files


def load_metadata_channels(metadata_path: str | Path | None, fallback: Iterable[str]) -> list[str]:
    if not metadata_path:
        return list(fallback)
    path = Path(metadata_path).expanduser()
    if not path.exists():
        warnings.warn(f"Metadata file not found: {path}; assuming config channel order.")
        return list(fallback)
    with path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    try:
        return list(metadata["coord"]["channel"])
    except KeyError:
        warnings.warn(f"No coord.channel in {path}; assuming config channel order.")
        return list(fallback)


def channel_indices(all_channels: list[str], requested: list[str]) -> list[int]:
    missing = [name for name in requested if name not in all_channels]
    if missing:
        raise ValueError(f"Channels missing from metadata: {missing[:8]}")
    return [all_channels.index(name) for name in requested]


def load_stat(path: str | Path | None, indices: list[int], default: float) -> np.ndarray:
    if not path:
        return np.full((len(indices), 1, 1), default, dtype=np.float32)
    stat_path = Path(path).expanduser()
    if not stat_path.exists():
        warnings.warn(f"Statistic file not found: {stat_path}; using {default}.")
        return np.full((len(indices), 1, 1), default, dtype=np.float32)
    arr = np.load(stat_path).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        return arr[indices, None, None]
    if arr.ndim == 3:
        return arr[indices]
    raise ValueError(f"Unsupported statistic shape {arr.shape} in {stat_path}")


def make_grid_features(height: int, width: int) -> torch.Tensor:
    lat = torch.linspace(-1.0, 1.0, height).view(1, height, 1).expand(1, height, width)
    lon = torch.linspace(-1.0, 1.0, width).view(1, 1, width).expand(1, height, width)
    return torch.cat([lat, lon], dim=0)


class PhysicalH5Dataset(Dataset):
    """Windowed physical-state dataset.

    Each sample returns a flattened history input and a one-step target:
    input shape: ``[(n_history + 1) * channels + optional_grid, H, W]``
    target shape: ``[channels, H, W]``.
    """

    def __init__(self, cfg: dict, split: str):
        self.cfg = cfg
        self.dataset_cfg = cfg["dataset"]
        self.training_cfg = cfg["training"]
        self.model_cfg = cfg["model"]
        self.split = split
        self.h5_path = self.dataset_cfg.get("h5_path", "fields")
        self.dt = int(self.dataset_cfg.get("dt", 1))
        self.n_history = int(self.dataset_cfg.get("n_history", 2))
        self.history_length = self.n_history + 1
        self.add_grid = bool(self.model_cfg.get("add_grid", True))

        split_key = {
            "train": "train_data_path",
            "valid": "valid_data_path",
            "inference": "inference_data_path",
        }[split]
        self.files = discover_hdf5_files(self.dataset_cfg[split_key])
        self.input_channel_names = list(self.dataset_cfg["input_channels"])
        self.output_channel_names = list(self.dataset_cfg["output_channels"])

        all_channels = load_metadata_channels(
            self.dataset_cfg.get("metadata_json_path"),
            self.dataset_cfg["channel_names"],
        )
        self.input_indices = channel_indices(all_channels, self.input_channel_names)
        self.output_indices = channel_indices(all_channels, self.output_channel_names)

        stats_cfg = self.dataset_cfg.get("normalization", {})
        self.input_mean = load_stat(stats_cfg.get("global_means_path"), self.input_indices, 0.0)
        self.input_std = load_stat(stats_cfg.get("global_stds_path"), self.input_indices, 1.0)
        self.output_mean = load_stat(stats_cfg.get("global_means_path"), self.output_indices, 0.0)
        self.output_std = load_stat(stats_cfg.get("global_stds_path"), self.output_indices, 1.0)
        self.input_std = np.maximum(self.input_std, 1.0e-6)
        self.output_std = np.maximum(self.output_std, 1.0e-6)

        self.file_lengths = [self._file_length(path) for path in self.files]
        self.samples = self._build_samples()
        if split == "train":
            limit = self.training_cfg.get("n_train_samples_per_epoch")
            if limit:
                self.samples = self.samples[: int(limit)]
        if not self.samples:
            raise ValueError(f"No valid samples found for split {split}")

        height, width = self._field_shape(self.files[0])
        self.height = height
        self.width = width
        self.grid_features = make_grid_features(height, width) if self.add_grid else None

    @property
    def input_channels(self) -> int:
        base = self.history_length * len(self.input_indices)
        return base + (2 if self.add_grid else 0)

    @property
    def output_channels(self) -> int:
        return len(self.output_indices)

    def _file_length(self, path: Path) -> int:
        with h5py.File(path, "r") as f:
            return int(f[self.h5_path].shape[0])

    def _field_shape(self, path: Path) -> tuple[int, int]:
        with h5py.File(path, "r") as f:
            _, _, height, width = f[self.h5_path].shape
        return int(height), int(width)

    def _build_samples(self) -> list[tuple[int, int]]:
        samples: list[tuple[int, int]] = []
        required_span = self.history_length * self.dt
        for file_idx, length in enumerate(self.file_lengths):
            max_start = length - required_span - 1
            for start in range(max_start + 1):
                samples.append((file_idx, start))
        return samples

    def _read_fields(self, file_idx: int, time_indices: list[int], channel_idx: list[int]) -> np.ndarray:
        path = self.files[file_idx]
        sorted_channels = sorted(set(channel_idx))
        restore_order = [sorted_channels.index(idx) for idx in channel_idx]
        with h5py.File(path, "r") as f:
            data = f[self.h5_path]
            frames = [data[t, sorted_channels, :, :][restore_order] for t in time_indices]
        return np.asarray(frames, dtype=np.float32)

    def _normalize_input(self, history: np.ndarray) -> np.ndarray:
        return (history - self.input_mean[None, ...]) / self.input_std[None, ...]

    def _normalize_output(self, target: np.ndarray) -> np.ndarray:
        return (target - self.output_mean) / self.output_std

    def denormalize_output(self, target: np.ndarray) -> np.ndarray:
        return target * self.output_std[None, ...] + self.output_mean[None, ...]

    def compose_model_input(self, normalized_history: np.ndarray) -> torch.Tensor:
        channels = normalized_history.reshape(-1, normalized_history.shape[-2], normalized_history.shape[-1])
        tensor = torch.from_numpy(channels.astype(np.float32))
        if self.grid_features is not None:
            tensor = torch.cat([tensor, self.grid_features], dim=0)
        return tensor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        file_idx, start = self.samples[index]
        history_times = [start + offset * self.dt for offset in range(self.history_length)]
        target_time = start + self.history_length * self.dt
        history = self._read_fields(file_idx, history_times, self.input_indices)
        target = self._read_fields(file_idx, [target_time], self.output_indices)[0]
        x = self.compose_model_input(self._normalize_input(history))
        y = torch.from_numpy(self._normalize_output(target).astype(np.float32))
        return x, y

    def rollout_sample(self, index: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
        file_idx, start = self.samples[index]
        history_times = [start + offset * self.dt for offset in range(self.history_length)]
        target_times = [
            start + (self.history_length + step) * self.dt
            for step in range(steps)
        ]
        if target_times[-1] >= self.file_lengths[file_idx]:
            raise IndexError("Requested rollout extends past the end of the source file.")
        history = self._read_fields(file_idx, history_times, self.input_indices)
        targets = self._read_fields(file_idx, target_times, self.output_indices)
        return self._normalize_input(history), self._normalize_output(targets)


def make_loader(cfg: dict, split: str, shuffle: bool) -> tuple[PhysicalH5Dataset, DataLoader]:
    dataset = PhysicalH5Dataset(cfg, split)
    batch_size = int(cfg["training"].get("batch_size", 1))
    num_workers = int(cfg["training"].get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
    )
    return dataset, loader
