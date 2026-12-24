"""Command line to compare a dynamics model with a recorded run (docs/12_dynamics.md)."""

import argparse
from pathlib import Path

from ..experiments.harness.model_check import check_run, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a dynamics model with a recorded drone flight or drive"
    )
    parser.add_argument("run", help="Folder of a run with replay.jsonl")
    parser.add_argument(
        "--model",
        help="package.module:function that returns a DynamicsModel "
        "(default: the ready model of the robot)",
    )
    parser.add_argument(
        "--window",
        type=float,
        metavar="SECONDS",
        help="How far the model predicts before it is compared (default: 0.1, "
        "or 0.5 for wheeled robots)",
    )
    args = parser.parse_args()
    if args.window is not None and not args.window > 0:
        parser.error("--window must be positive")
    try:
        checks = check_run(Path(args.run), args.model, args.window)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(report(checks))


if __name__ == "__main__":
    main()
