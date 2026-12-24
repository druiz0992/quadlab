"""Command line to compare runs in one picture (docs/7_experiments.md)."""

import argparse
from pathlib import Path

from ..experiments.harness.flight_curves import TimeRange, plot_runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare up to three finished runs in one picture"
    )
    parser.add_argument("runs", nargs="+", type=Path, help="Output folders of runs")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/plot.png"),
        help="Picture to write (.png, .svg, or .pdf); an existing one is "
        "overwritten (default outputs/plot.png)",
    )
    parser.add_argument(
        "--from",
        dest="start_s",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Show only what happens after this simulation time",
    )
    parser.add_argument(
        "--to",
        dest="end_s",
        type=float,
        default=float("inf"),
        metavar="SECONDS",
        help="Show only what happens before this simulation time",
    )
    args = parser.parse_args()
    try:
        print(plot_runs(args.runs, args.output, TimeRange(args.start_s, args.end_s)))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Picture: {args.output}")


if __name__ == "__main__":
    main()
