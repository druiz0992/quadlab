"""Compare a dynamics model with a recorded drone flight.

Reads a run folder with ``replay.jsonl`` (true motion, recorded with
``algorithms.record_bus``) and ``commands.jsonl`` (rotor commands), and gives
the model the thrust the rotors really had:

- the commanded speed takes effect at ``release_sim_time_ns``, and the motor
  follows it with its own delay (``motors.time_constant_up_s`` / ``_down_s``);
- thrust = thrust coefficient × speed², averaged over each interval.

Turn rates are not in the recording. They come from the change of attitude
over two intervals, so record at 250 Hz or more
(``configs/algorithms/record_model_check.json``). Battery, ground effect, and
payload are not in the reconstructed thrust. Only for drones.
"""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...core.algorithms import AlgorithmContext
from ...core.loading import load_object
from ...core.serialization import decode
from ...dynamics.flight_check import AxisCheck, FlightSignals, check_model
from ...dynamics.model import DynamicsModel
from .replay import read_log

Array = NDArray[np.float64]
DEFAULT_MODEL = "robotlab.dynamics.multirotor:multirotor_model"
MOTOR_STEP_S = 0.001
# The slowest recording whose turn rates and thrusts are still usable.
MAX_INTERVAL_S = 0.0101


def check_run(
    run: Path, model_spec: str = DEFAULT_MODEL, window_s: float = 0.1, skip_s: float = 1
) -> list[AxisCheck]:
    """Check the model ``package.module:function`` against the flight in ``run``.

    The function gets the flight's ``AlgorithmContext`` and returns a
    ``DynamicsModel``. The first ``skip_s`` seconds are left out. Raises
    ValueError for a flight or a model that can't be used.
    """
    context, flight = load_flight(run, skip_s)
    model = load_object(model_spec, "Model")(context)
    if not isinstance(model, DynamicsModel):
        raise ValueError(f"{model_spec} must return a DynamicsModel")
    return check_model(model, flight, window_s)


def load_flight(run: Path, skip_s: float) -> tuple[AlgorithmContext, FlightSignals]:
    """The context and the true signals of a recorded drone flight."""
    log = run / "replay.jsonl"
    if not log.is_file():
        raise ValueError(
            f"{run} has no replay.jsonl. Fly again with "
            "--drone configs/algorithms/record_model_check.json"
        )
    header, events = read_log(log)
    settings = header["settings"]
    if settings["robot"]["kind"] != "multirotor":
        raise ValueError("Only drone flights can be checked")
    truth = [event for event in events if event["event"] == "truth"]
    time_s = np.array([event["sim_time_ns"] for event in truth]) * 1e-9
    if len(time_s) < 3 or np.median(np.diff(time_s)) > MAX_INTERVAL_S:
        raise ValueError(
            "The flight must be recorded at 100 Hz or more. Fly again with "
            "--drone configs/algorithms/record_model_check.json"
        )
    attitude = np.array([event["quaternion_xyzw"] for event in truth])
    values = {
        "position": np.array([event["position_m"] for event in truth]),
        "velocity": np.array([event["velocity_mps"] for event in truth]),
        "attitude": attitude,
        "body_rates": body_rates(time_s, attitude),
        "rotor_thrust": rotor_thrust(
            time_s, _commands(run / "commands.jsonl"), settings["motors"]
        ),
    }
    # The first and last turn rates are missing.
    keep = np.flatnonzero(time_s >= time_s[0] + skip_s)
    keep = keep[(keep > 0) & (keep < len(time_s) - 1)]
    flight = FlightSignals(time_s[keep], {k: v[keep] for k, v in values.items()})
    return decode(header["context"]), flight


def body_rates(time_s: Array, attitude: Array) -> Array:
    """Turn rates in body axes (rad/s) from the attitudes just before and
    after each time. The first and last rows are zero."""
    rotation = Rotation.from_quat(attitude)
    rates = np.zeros((len(time_s), 3))
    # Seen from the middle attitude: from the previous one, and to the next.
    past = (rotation[:-2].inv() * rotation[1:-1]).as_rotvec()
    future = (rotation[1:-1].inv() * rotation[2:]).as_rotvec()
    rates[1:-1] = (past + future) / (time_s[2:] - time_s[:-2])[:, None]
    return rates


def _commands(path: Path) -> tuple[Array, Array]:
    """Times (s) at which the commands took effect, and rotor speeds (rad/s)."""
    if not path.is_file():
        raise ValueError("The flight has no commands.jsonl: use rotor-thrust control")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    if not lines:
        raise ValueError("The flight has no rotor commands")
    times = np.array([line["release_sim_time_ns"] for line in lines]) * 1e-9
    return times, np.array([line["motor_speed_rad_s"] for line in lines], float)


def rotor_thrust(
    time_s: Array, commands: tuple[Array, Array], motors: Mapping[str, Any]
) -> Array:
    """Mean thrust (N) of each rotor in the interval after each time.

    The motors start at the first commanded speed, so skip the first moments.
    """
    released_s, targets = commands
    grid = np.arange(time_s[0], time_s[-1] + MOTOR_STEP_S, MOTOR_STEP_S)
    # The newest command released by each moment (half a step of tolerance).
    newest = np.searchsorted(released_s, grid + MOTOR_STEP_S / 2, side="right") - 1
    up = 1 - np.exp(-MOTOR_STEP_S / motors["time_constant_up_s"])
    down = 1 - np.exp(-MOTOR_STEP_S / motors["time_constant_down_s"])
    speed = targets[max(newest[0], 0)].copy()
    impulse = np.zeros((len(grid) + 1, targets.shape[1]))  # sum of thrust so far
    for k, command in enumerate(newest):
        target = targets[max(command, 0)]
        speed += np.where(target > speed, up, down) * (target - speed)
        thrust = motors["thrust_coefficient_n_s2"] * speed**2
        impulse[k + 1] = impulse[k] + thrust
    ends = np.round((time_s - time_s[0]) / MOTOR_STEP_S).astype(int)
    mean = np.diff(impulse[ends], axis=0) / np.diff(ends)[:, None]
    return np.vstack([mean, mean[-1:]])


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
