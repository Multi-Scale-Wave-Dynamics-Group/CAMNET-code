#!/usr/bin/env python3
"""Run autoregressive inference with the independent compact SFNO pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sfno_pipeline.config import load_config
from sfno_pipeline.engine import run_inference


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run compact SFNO inference.")
    parser.add_argument("--config-file", default="config/sfno_pipeline.yaml")
    parser.add_argument("--config-name", default="physical_sfno")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config_file, args.config_name)
    if args.device is not None:
        cfg["run"]["device"] = args.device
    out_dir = run_inference(
        cfg,
        checkpoint_path=args.checkpoint,
        sample_index=args.sample_index,
        steps=args.steps,
        run_name=args.run_name,
    )
    print(f"saved inference outputs to {out_dir}")


if __name__ == "__main__":
    main()
