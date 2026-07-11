"""Configuration helpers for the independent SFNO pipeline."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def expand_channels(dataset_cfg: dict[str, Any]) -> list[str]:
    explicit = dataset_cfg.get("channel_names")
    if explicit:
        return list(explicit)

    variables = dataset_cfg.get("variables", [])
    levels = dataset_cfg.get("level_indices", [])
    if not variables or not levels:
        raise ValueError("Set dataset.channel_names or both dataset.variables and dataset.level_indices.")
    return [f"{variable}_level_idx_{level}" for level in levels for variable in variables]


def substitute_paths(value: Any, context: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {key: substitute_paths(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute_paths(item, context) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(context.get(key, match.group(0)))

    return re.sub(r"\$\{(\w+)\}", replace, value)


def load_config(path: str | os.PathLike[str], config_name: str) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base = raw.get("base", {})
    named = raw.get("configs", {}).get(config_name)
    if named is None:
        available = ", ".join(sorted(raw.get("configs", {}).keys()))
        raise KeyError(f"Unknown config '{config_name}'. Available configs: {available}")

    cfg = deep_update(base, named)
    cfg["name"] = config_name
    cfg["config_path"] = str(config_path)

    dataset = cfg.setdefault("dataset", {})
    dataset["channel_names"] = expand_channels(dataset)
    dataset.setdefault("input_channels", dataset["channel_names"])
    dataset.setdefault("output_channels", dataset["channel_names"])

    context = {
        "package_root": str(config_path.parents[1]),
        "config_dir": str(config_path.parent),
        "base_dir": dataset.get("base_dir", ""),
        "dataset_name": dataset.get("dataset_name", ""),
    }
    cfg = substitute_paths(cfg, context)
    return cfg


def save_resolved_config(cfg: dict[str, Any], output_path: str | os.PathLike[str]) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
