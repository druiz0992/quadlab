"""The true motion and inputs of a recorded run, for ``robotlab-check-model``.

``load_signals`` reads a run folder with ``replay.jsonl`` (true motion,
recorded with ``algorithms.record_bus``). The names are those of the ready
models (dynamics/multirotor.py, dynamics/car.py).

**Drones.** Inputs: the thrust the rotors really had, from ``commands.jsonl``:

- the commanded speed takes effect at ``release_sim_time_ns``, and the motor
  follows it with its own delay (``motors.time_constant_up_s`` / ``_down_s``);
- thrust = thrust coefficient × speed², averaged over each interval.

Battery, ground effect, and payload are not in it.

**Wheeled robots.** Inputs: the true steering angle and tyre force from
``wheels.jsonl`` (50 Hz), averaged over each interval.

Turn rates are not in the recording. They come from the change of attitude
over two intervals, so a drone must record at 250 Hz or more
(``configs/algorithms/record_model_check.json``).
"""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...core.algorithms import AlgorithmContext
from ...core.wheeled_vehicle import WheeledProperties
from ...dynamics.flight_check import FlightSignals
from .replay import read_log
from .replay_log import recorded_context

Array = NDArray[np.float64]
MOTOR_STEP_S = 0.001
# The slowest recording whose turn rates and thrusts are still usable.
MAX_INTERVAL_S = 0.0101
RECORD_HINT = (
    "Run again with --config configs/algorithms/record_model_check.json (drones) "
    "or configs/algorithms/record_replay.json (wheeled robots)"
)


def load_signals(run: Path, skip_s: float) -> tuple[AlgorithmContext, FlightSignals]:
    """The context and the true signals of a recorded run, without its first
    ``skip_s`` seconds. Raises ValueError for a run that can't be used."""
    log = run / "replay.jsonl"
    if not log.is_file():
        raise ValueError(f"{run} has no replay.jsonl. {RECORD_HINT}")
    header, events = read_log(log)
    settings, context = header["settings"], recorded_context(header)
    truth = [event for event in events if event["event"] == "truth"]
    time_s = np.array([event["sim_time_ns"] for event in truth]) * 1e-9
    if len(time_s) < 3 or np.median(np.diff(time_s)) > MAX_INTERVAL_S:
        raise ValueError(f"The run must be recorded at 100 Hz or more. {RECORD_HINT}")
    position = np.array([event["position_m"] for event in truth])
    velocity = np.array([event["velocity_mps"] for event in truth])
    attitude = np.array([event["quaternion_xyzw"] for event in truth])
    rates = body_rates(time_s, attitude)
    # The first and last turn rates are missing.
    keep = np.flatnonzero(time_s >= time_s[0] + skip_s)
    keep = keep[(keep > 0) & (keep < len(time_s) - 1)]
    if context.wheeled is not None:
        motion = _planar_motion(position, velocity, attitude, rates)
        inputs = _wheel_inputs(run / "wheels.jsonl", context.wheeled)
        return context, _wheeled_signals(time_s, motion, keep, inputs)
    values = {
        "position": position,
        "velocity": velocity,
        "attitude": attitude,
        "body_rates": rates,
        "rotor_thrust": rotor_thrust(
            time_s, _commands(run / "commands.jsonl"), settings["motors"]
        ),
    }
    return context, FlightSignals(time_s[keep], {k: v[keep] for k, v in values.items()})


def _planar_motion(
    position: Array, velocity: Array, attitude: Array, rates: Array
) -> dict[str, Array]:
    """The motion seen from above. The yaw has no jumps at ±180°."""
    rotation = Rotation.from_quat(attitude)
    return {
        "position": position[:, :2],
        "yaw": np.unwrap(rotation.as_euler("ZYX")[:, 0])[:, None],
        "velocity_body": rotation.inv().apply(velocity)[:, :2],
        "yaw_rate": rates[:, 2:],
    }


def _wheel_inputs(path: Path, vehicle: WheeledProperties) -> dict[int, list[float]]:
    """Mean angle of the steered wheels (rad) and total tyre force along the
    wheels (N), by time in ns."""
    if not path.is_file():
        raise ValueError("The run has no wheels.jsonl")
    steered = vehicle.mask("steered")
    inputs = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            angles = np.array(row["steer_rad"])[steered]
            inputs[round(row["time"] * 1e9)] = [
                float(angles.mean()) if len(angles) else 0.0,
                float(np.sum(row["longitudinal_n"])),
            ]
    return inputs


def _wheeled_signals(
    time_s: Array,
    motion: Mapping[str, Array],
    keep: NDArray[np.int64],
    inputs: Mapping[int, list[float]],
) -> FlightSignals:
    """Motion at the times of the wheel recording, with the inputs."""
    stamps = np.round(time_s * 1e9).astype(np.int64)
    both = np.array([k for k in keep if int(stamps[k]) in inputs], int)
    if len(both) < 2:
        raise ValueError("The wheel recording does not match the motion")
    at_time = np.array([inputs[int(stamps[k])] for k in both], float)
    mean = np.vstack([(at_time[:-1] + at_time[1:]) / 2, at_time[-1:]])
    values = {name: rows[both] for name, rows in motion.items()}
    values.update(steering=mean[:, :1], wheel_force=mean[:, 1:])
    return FlightSignals(time_s[both], values)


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
