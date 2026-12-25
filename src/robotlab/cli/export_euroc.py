"""Command line for the EuRoC export (see experiments/harness/euroc_export.py)."""

import argparse
from pathlib import Path

from ..experiments.harness.euroc_export import export_euroc, summary_lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a recorded run (replay.jsonl with camera images) as a "
        "EuRoC sequence for visual and visual-inertial odometry tools"
    )
    parser.add_argument("run", help="Run directory or replay.jsonl file")
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args()
    log = Path(args.run)
    if log.is_dir():
        log = log / "replay.jsonl"
    try:
        report = export_euroc(log, Path(args.output))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for line in summary_lines(report):
        print(line)
    print(f"EuRoC sequence: {Path(args.output) / 'mav0'}")
