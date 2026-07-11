#!/usr/bin/env python3
"""Train the independent compact SFNO pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sfno_pipeline.config import load_config
from sfno_pipeline.engine import fit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train compact SFNO.")
    parser.add_argument("--config-file", default="config/sfno_pipeline.yaml")
    parser.add_argument("--config-name", default="physical_sfno")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config_file, args.config_name)
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.learning_rate is not None:
        cfg["training"]["learning_rate"] = args.learning_rate
    if args.device is not None:
        cfg["run"]["device"] = args.device
    fit(cfg, run_name=args.run_name, resume=args.resume)


if __name__ == "__main__":
    main()
