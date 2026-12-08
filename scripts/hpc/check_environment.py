#!/usr/bin/env python3
"""Validate historical package metadata plus existing base and data paths."""

import argparse
import json
from pathlib import Path

from jev.preflight import inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--gpu", action="store_true", help="only inside a Slurm allocation; includes full train/val hashes")
    args = parser.parse_args()
    report = inspect(args.base_model, args.data_dir, json.loads(args.config.read_text()), gpu=args.gpu)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["version_mismatches"]:
        raise SystemExit("historical dependency check failed; see version_mismatches")


if __name__ == "__main__":
    main()
