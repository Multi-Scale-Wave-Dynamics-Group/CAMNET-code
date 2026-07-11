"""Validate the extracted CAMNET SFNO configuration and WACCM-X inputs."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

# Allow direct execution from a source checkout without requiring installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camnet.models import model_registry
from camnet.utils.YParams import YParams
from camnet.utils.parse_dataset_metada import parse_dataset_metadata


def require_file(path: str, label: str) -> Path:
    result = Path(path)
    if not result.is_file():
        raise FileNotFoundError(f"Missing {label}: {result}")
    return result


def h5_files(path: str, label: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(path, "*.h5")))
    if not files:
        raise FileNotFoundError(f"No HDF5 files found for {label}: {path}")
    return files


def validate_split(files: list[str], h5_path: str, channels: int, grid: tuple[int, int]) -> list[str]:
    years = []
    for filename in files:
        with h5py.File(filename, "r") as handle:
            if h5_path not in handle:
                raise KeyError(f"{filename} does not contain HDF5 dataset {h5_path!r}")
            shape = handle[h5_path].shape
        if len(shape) != 4 or shape[1:] != (channels, *grid):
            raise ValueError(
                f"Unexpected field shape in {filename}: {shape}; "
                f"expected (time, {channels}, {grid[0]}, {grid[1]})"
            )
        years.append(Path(filename).stem)
    return years


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", default="config/sfnonet.yaml")
    parser.add_argument("--config-name", default="sfno_linear_73chq_sc3_layers8_edim384_asgl2")
    args = parser.parse_args()

    params = YParams(args.config_file, args.config_name)
    params, _ = parse_dataset_metadata(params.metadata_json_path, params)

    if params.nettype != "SFNO":
        raise ValueError(f"Expected nettype SFNO, found {params.nettype!r}")
    if params.get("tracer_finetune", False):
        raise ValueError("Physical SFNO config incorrectly enables tracer_finetune")
    if "SFNO" not in model_registry.list_models():
        raise RuntimeError("SFNO is not registered in the camnet.models entry-point group")

    grid = (len(params.lat), len(params.lon))
    channel_count = len(params.in_channels)
    if grid[0] % params.scale_factor or grid[1] % params.scale_factor:
        raise ValueError(f"Grid {grid} is not divisible by SFNO scale_factor={params.scale_factor}")

    train_files = h5_files(params.train_data_path, "training")
    valid_files = h5_files(params.valid_data_path, "validation")
    train_years = validate_split(train_files, params.h5_path, channel_count, grid)
    valid_years = validate_split(valid_files, params.h5_path, channel_count, grid)

    means = np.load(require_file(params.global_means_path, "global means"), mmap_mode="r")
    stds = np.load(require_file(params.global_stds_path, "global standard deviations"), mmap_mode="r")
    time_means = np.load(require_file(params.time_means_path, "time means"), mmap_mode="r")
    expected_stats = (1, channel_count, 1, 1)
    if means.shape != expected_stats or stds.shape != expected_stats:
        raise ValueError(
            f"Expected mean/std shapes {expected_stats}; found {means.shape} and {stds.shape}"
        )
    if time_means.shape != (1, channel_count, *grid):
        raise ValueError(f"Unexpected time-mean shape: {time_means.shape}")
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or np.any(stds <= 0):
        raise ValueError("Normalization statistics contain non-finite values or non-positive standard deviations")

    if params.add_orography:
        require_file(params.orography_path, "orography invariant")
    if params.add_landmask:
        require_file(params.landmask_path, "land-mask invariant")

    report = {
        "status": "ok",
        "config": args.config_name,
        "nettype": params.nettype,
        "dataset": params.dataset_name,
        "train_years": train_years,
        "valid_years": valid_years,
        "channels": channel_count,
        "grid": list(grid),
        "history_steps": params.n_history,
        "forecast_dt_hours": params.dt * params.dhours,
        "registered_models": sorted(model_registry.list_models()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
