#!/usr/bin/env python3
"""Validate and summarize prepared dataset inputs."""

import argparse
import json
from pathlib import Path

from spatialmind.data.statistics import DatasetStatistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()

    report = DatasetStatistics.scan(args.root)
    output = args.root / "statistics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
