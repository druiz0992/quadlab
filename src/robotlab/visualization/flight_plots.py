"""One picture that compares runs: the path, and errors over time.

``draw_flights`` gets the curves of up to three runs and returns a Matplotlib
figure. A graph is left out if no run has data for it. Reading the run
folders is in experiments/harness/flight_curves.py.

There are at most three runs because lines cross in these graphs, and a
fourth colour is hard to tell apart, above all for colourblind people.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Array = NDArray[np.float64]
# Blue, orange, aqua: checked for colourblind readers. Always in this order.
RUN_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
MAX_RUNS = len(RUN_COLORS)
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ERROR, TILT = "Position error (m)", "Tilt (°)"
LINE, SPEED, STEER = "Distance from the line (m)", "Speed (m/s)", "Steering (°)"
THRUST, ESTIMATE = "Strongest rotor (N)", "Estimate error (m)"
TIME_GRAPHS = (ERROR, LINE, SPEED, STEER, TILT, THRUST, ESTIMATE)
# Graphs that also have values below zero: + is left.
SIGNED_GRAPHS = (STEER,)


@dataclass(frozen=True)
class Curve:
    """Values over simulation time (s)."""

    time_s: Array
    values: Array


@dataclass(frozen=True)
class FlightCurves:
    """What is drawn of one run. ``path_m`` and ``wanted_path_m`` have one row
    (x, y) per sample; ``over_time`` has curves by graph name (TIME_GRAPHS)."""

    name: str
    path_m: Array
    wanted_path_m: Array | None = None
    over_time: dict[str, Curve] = field(default_factory=dict)
    max_rotor_thrust_n: float | None = None


def draw_flights(flights: Sequence[FlightCurves]) -> "Figure":
    """The figure for one to three runs; ValueError for another number."""
    from matplotlib.figure import Figure

    if not 1 <= len(flights) <= MAX_RUNS:
        raise ValueError(f"Compare 1 to {MAX_RUNS} runs, not {len(flights)}")
    graphs = [g for g in TIME_GRAPHS if any(g in f.over_time for f in flights)]
    height = max(5.5, 2.1 * len(graphs) + 0.8)
    figure = Figure(figsize=(14, height), facecolor=SURFACE, layout="constrained")
    halves = figure.add_gridspec(1, 2, width_ratios=(1, 1.4))
    left, right = (figure.add_subfigure(halves[0, i]) for i in (0, 1))
    for part in (left, right):
        part.set_facecolor(SURFACE)
    path_axes = left.subplots()
    _draw_paths(path_axes, flights)
    axes = right.subplots(len(graphs), 1, sharex=True, squeeze=False)[:, 0]
    for ax, graph in zip(axes, graphs):
        _draw_graph(ax, graph, flights)
    axes[-1].set_xlabel("Simulation time (s)", color=MUTED)
    handles, labels = path_axes.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside upper left",
        ncols=len(labels),
        frameon=False,
        labelcolor=INK,
    )
    return figure


def _draw_paths(ax: "Axes", flights: Sequence[FlightCurves]) -> None:
    """Seen from above. The wanted path is that of the first run with one."""
    wanted = next(
        (f.wanted_path_m for f in flights if f.wanted_path_m is not None), None
    )
    if wanted is not None:
        ax.plot(*wanted.T, color=MUTED, linewidth=1.2, linestyle="--", label="wanted")
    for flight, color in zip(flights, RUN_COLORS):
        ax.plot(*flight.path_m.T, color=color, linewidth=2, label=flight.name)
        ax.plot(
            *flight.path_m[0],
            marker="o",
            markersize=8,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, "Path from above (● = start)")
    ax.set_xlabel("x (m)", color=MUTED)
    ax.set_ylabel("y (m)", color=MUTED)


def _draw_graph(ax: "Axes", graph: str, flights: Sequence[FlightCurves]) -> None:
    for flight, color in zip(flights, RUN_COLORS):
        curve = flight.over_time.get(graph)
        if curve is not None:
            ax.plot(curve.time_s, curve.values, color=color, linewidth=1.6)
    if graph == THRUST:
        _draw_limit(ax, flights)
    if graph in SIGNED_GRAPHS:
        ax.axhline(0, color=MUTED, linewidth=1)
    else:
        ax.set_ylim(bottom=0)
    _style(ax, graph)


def _draw_limit(ax: "Axes", flights: Sequence[FlightCurves]) -> None:
    """The most a rotor can give, if it is the same for all runs."""
    limits = {f.max_rotor_thrust_n for f in flights if THRUST in f.over_time}
    if len(limits) != 1 or (limit := limits.pop()) is None:
        return
    ax.axhline(limit, color=MUTED, linewidth=1)
    ax.annotate(
        f"limit {limit:.3g} N",
        (1, limit),
        xycoords=("axes fraction", "data"),
        xytext=(-4, -3),
        textcoords="offset points",
        ha="right",
        va="top",
        color=MUTED,
        fontsize=8,
    )


def _style(ax: "Axes", title: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
