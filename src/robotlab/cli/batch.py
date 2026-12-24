"""Command line for batch experiments (see experiments/harness/batch.py)."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from ..experiments.harness.batch import (
    aggregate,
    baseline_from,
    batch_comparison,
    check_baseline,
    execute,
    expand_runs,
    health_failed,
    load_experiment,
    resolved_seed_paths,
    DEFAULT_METRICS,
)
from .common import run_reporting_errors


def main() -> None:
    """``robotlab-batch``: exits 1 if a run failed or ``--check`` found a
    regression, 2 for invalid options."""
    parser = _parser()
    args = parser.parse_args()
    try:
        experiment = load_experiment(args.experiment)
        runs = expand_runs(experiment, resolved_seed_paths(experiment))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.dry_run:
        for run in runs:
            print(run.name, run.group, json.dumps(run.overrides))
        return
    output = Path(args.output)
    parallel = args.parallel or experiment.get("parallel", 1)
    # Ctrl-C/SIGTERM stop the running children, which save their results.
    results = run_reporting_errors(
        parser, lambda: execute(experiment, runs, output, parallel=parallel)
    )
    metrics = list(experiment.get("metrics") or DEFAULT_METRICS)
    table = aggregate(results, metrics)
    report = dict(experiment=experiment, runs=results, aggregate=table)
    failed, unhealthy = _print_failures(results)
    if args.save_baseline:
        _save_baseline(parser, experiment.get("baseline"), table)
    if args.check:
        failed |= not _check(parser, experiment, table, report, unhealthy)
    (output / "batch-results.json").write_text(json.dumps(report, indent=2) + "\n")
    comparison = batch_comparison(table, metrics, experiment.get("tolerances", {}))
    (output / "comparison.md").write_text(comparison)
    print(comparison)
    _print_table(table)
    print(f"Results: {output / 'batch-results.json'}, {output / 'comparison.md'}")
    sys.exit(1 if failed else 0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a seed/parameter sweep of robotlab missions and aggregate metrics"
    )
    parser.add_argument("experiment", help="Experiment JSON (configs/experiments/)")
    parser.add_argument("--output", required=True, help="Fresh batch output directory")
    parser.add_argument(
        "--parallel", type=int, help="Concurrent runs (default: file or 1)"
    )
    parser.add_argument("--dry-run", action="store_true", help="List runs only")
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Write group means to the baseline file",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with the baseline; exit 1 on regression or a failed run",
    )
    return parser


def _print_failures(results: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Name the bad runs. Returns whether a run failed to finish, and the
    names of runs left out of the averages by their health verdict."""
    failed = [r["name"] for r in results if r["exit_code"] != 0]
    if failed:
        print(f"Runs failed: {failed} (see batch.log in each run directory)")
    unhealthy = [r["name"] for r in results if health_failed(r)]
    if unhealthy:
        print(f"Health verdict failed (excluded from aggregates): {unhealthy}")
    return bool(failed), unhealthy


def _save_baseline(
    parser: argparse.ArgumentParser, path: str | None, table: dict[str, Any]
) -> None:
    """Write the group averages as the values to compare with later."""
    if not path:
        parser.error("--save-baseline needs a baseline path in the experiment")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(baseline_from(table), indent=2) + "\n")
    print(f"Baseline written: {path}")


def _check(
    parser: argparse.ArgumentParser,
    experiment: dict[str, Any],
    table: dict[str, Any],
    report: dict[str, Any],
    unhealthy: list[str],
) -> bool:
    """Compare with the baseline and add the result to ``report``. True if no
    average moved too far and every run was healthy."""
    path = experiment.get("baseline")
    if not path or not Path(path).exists():
        parser.error("--check needs an existing baseline file")
    baseline = json.loads(Path(path).read_text())
    failures = check_baseline(table, baseline, experiment.get("tolerances", {}))
    report["regressions"] = failures
    for failure in failures:
        print("REGRESSION", json.dumps(failure))
    report["health_failed_runs"] = unhealthy
    passed = not (failures or unhealthy)
    print("Baseline check:", "passed" if passed else "FAILED")
    return passed


def _print_table(table: dict[str, Any]) -> None:
    """Mean and spread of every metric, per group."""
    for group, metrics_table in table.items():
        print(f"[{group}]")
        for metric, stats in metrics_table.items():
            if metric == "excluded_runs":
                if stats:
                    print(f"  excluded (health failed): {stats}")
            elif stats.get("count"):
                print(
                    f"  {metric}: mean {stats['mean']:.6g} ± {stats['std']:.3g} (n={stats['count']})"
                )


if __name__ == "__main__":
    main()
