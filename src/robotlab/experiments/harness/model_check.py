"""Compare a dynamics model with a recorded run (``robotlab-check-model``).

What really happened is read in recorded_signals.py, and compared in
dynamics/flight_check.py.
"""

from pathlib import Path

from ...core.algorithms import AlgorithmContext
from ...core.loading import load_object
from ...dynamics.flight_check import AxisCheck, check_model
from ...dynamics.model import DynamicsModel
from .recorded_signals import load_signals

DRONE_MODEL = "robotlab.dynamics.multirotor:multirotor_model"
CAR_MODEL = "robotlab.dynamics.car:car_model"
# A car reacts more slowly: in 0.1 s its sideways speed hardly changes.
DRONE_WINDOW_S, CAR_WINDOW_S = 0.1, 0.5


def check_run(
    run: Path,
    model_spec: str | None = None,
    window_s: float | None = None,
    skip_s: float = 1.0,
) -> list[AxisCheck]:
    """Check the model ``package.module:function`` against the recorded ``run``.

    The function gets the run's ``AlgorithmContext`` and returns a
    ``DynamicsModel``. None means the ready model, or the usual window, for
    that robot. The first
    ``skip_s`` seconds are left out. Raises ValueError for a run or a model
    that can't be used.
    """
    context, flight = load_signals(run, skip_s)
    spec = model_spec or default_model(context)
    model = load_object(spec, "Model")(context)
    if not isinstance(model, DynamicsModel):
        raise ValueError(f"{spec} must return a DynamicsModel")
    if window_s is None:
        window_s = DRONE_WINDOW_S if context.wheeled is None else CAR_WINDOW_S
    return check_model(model, flight, window_s)


def default_model(context: AlgorithmContext) -> str:
    """The ready model for the robot in ``context``."""
    return DRONE_MODEL if context.wheeled is None else CAR_MODEL


def report(checks: list[AxisCheck]) -> str:
    """The results as a table for people."""
    lines = [
        f"{'state':<14}{'axis':<6}{'change':>10}{'error':>10}{'corr.':>8}  verdict"
    ]
    for c in checks:
        axis = "xyz"[c.axis] if c.axis < 3 else str(c.axis)
        lines.append(
            f"{c.state:<14}{axis:<6}{c.change_rms:>10.4f}{c.error_rms:>10.4f}"
            f"{c.correlation:>8.2f}  {c.verdict}"
        )
    return "\n".join(lines)
