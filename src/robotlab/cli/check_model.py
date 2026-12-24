"""Command line to compare a dynamics model with a flight (docs/12_dynamics.md)."""

import argparse
from pathlib import Path

from ..experiments.harness.model_check import DEFAULT_MODEL, check_run, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a dynamics model with a recorded drone flight"
    )
    parser.add_argument("run", help="Folder of a flight with replay.jsonl")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="package.module:function that returns a DynamicsModel "
        "(default: the drone model)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=0.1,
        metavar="SECONDS",
        help="How far the model predicts before it is compared (default 0.1)",
    )
    args = parser.parse_args()
    if not args.window > 0:
        parser.error("--window must be positive")
    try:
        checks = check_run(Path(args.run), args.model, args.window)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(report(checks))


if __name__ == "__main__":
    main()
