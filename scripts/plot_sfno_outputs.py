#!/usr/bin/env python3
"""Plot compact SFNO inference outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sfno_pipeline.config import load_config
from sfno_pipeline.plotting import plot_metric_curves, plot_prediction_target_maps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot compact SFNO outputs.")
    parser.add_argument("--config-file", default="config/sfno_pipeline.yaml")
    parser.add_argument("--config-name", default="physical_sfno")
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--acc-curves", default=None)
    parser.add_argument("--rmse-curves", default=None)
    parser.add_argument("--channels", nargs="+", default=None)
    parser.add_argument("--leads", nargs="+", type=int, default=[0, 3, 6])
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config_file, args.config_name)
    channel_names = cfg["dataset"]["output_channels"]
    channels = args.channels or cfg["plotting"].get("channels", channel_names[:3])
    plot_prediction_target_maps(
        prediction_path=args.prediction,
        target_path=args.target,
        channel_names=channel_names,
        requested_channels=channels,
        leads=args.leads,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )
    plot_metric_curves(args.acc_curves, channel_names, channels, "acc", args.out_dir, args.dpi)
    plot_metric_curves(args.rmse_curves, channel_names, channels, "rmse", args.out_dir, args.dpi)


if __name__ == "__main__":
    main()
