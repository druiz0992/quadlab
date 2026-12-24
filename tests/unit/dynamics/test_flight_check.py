"""The check must accept a right model, and name what is wrong with others."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("casadi")

from robotlab.dynamics import DynamicsModel  # noqa: E402
from robotlab.dynamics.examples.pendulum import pendulum_model  # noqa: E402
from robotlab.dynamics.flight_check import FlightSignals, check_model  # noqa: E402
from robotlab.experiments.harness.model_check import (  # noqa: E402
    CAR_MODEL,
    default_model,
)
from robotlab.experiments.harness.recorded_signals import (  # noqa: E402
    body_rates,
    load_signals,
    rotor_thrust,
)

from robotlab.experiments.harness.replay_log import ReplayRecorder  # noqa: E402
from robotlab.testing.plugins import nominal_wheeled, synthetic_context  # noqa: E402


def _swing() -> FlightSignals:
    """A real pendulum of 1 kg, pushed around for 5 s."""
    model, time = pendulum_model(), np.arange(500, dtype=np.float64) * 0.01
    torque = np.sin(3 * time) + 0.5 * np.sin(11 * time)
    states = [np.array([0.2, 0.0])]
    for k in range(499):
        states.append(model.step(states[-1], [torque[k]], 0.01))
    angle, rate = np.array(states).T
    signals = dict(angle=angle, rate=rate, torque=torque)
    return FlightSignals(time, {k: v[:, None] for k, v in signals.items()})


def _verdicts(model: DynamicsModel) -> dict[str, str]:
    return {c.state: c.verdict for c in check_model(model, _swing())}


def test_the_right_model_is_good_and_exact() -> None:
    checks = check_model(pendulum_model(), _swing())
    assert [c.verdict for c in checks] == ["good", "good"]
    assert max(c.error_rms for c in checks) < 1e-9


def test_a_wrong_sign_and_a_wrong_mass_are_noticed() -> None:
    def backwards(x: Any, u: Any) -> dict[str, Any]:
        return {"angle": x.rate, "rate": -4 * u.torque + 19.62 * x.angle}

    wrong = DynamicsModel({"angle": 1, "rate": 1}, {"torque": 1}, backwards)
    assert _verdicts(wrong)["rate"] == "wrong sign?"
    assert _verdicts(pendulum_model(mass_kg=3.0))["rate"] == "inaccurate"


def test_unknown_names_and_short_flights_are_explained() -> None:
    other = DynamicsModel({"tilt": 1}, {"torque": 1}, lambda x, u: {"tilt": u.torque})
    with pytest.raises(ValueError, match="no 'tilt'.*angle"):
        check_model(other, _swing())
    with pytest.raises(ValueError, match="too short"):
        check_model(pendulum_model(), _swing(), window_s=3.0)


def test_body_rates_come_back_from_the_attitude() -> None:
    time, rate = np.arange(50, dtype=np.float64) * 0.004, np.array([0.5, -0.2, 1.0])
    start = Rotation.from_euler("xyz", [0.3, 0.2, 1.0])
    attitude = (start * Rotation.from_rotvec(time[:, None] * rate)).as_quat()
    np.testing.assert_allclose(body_rates(time, attitude)[1:-1], [rate] * 48, atol=1e-9)


def test_rotor_thrust_follows_the_command_with_the_motor_delay() -> None:
    motors = dict(
        time_constant_up_s=0.02, time_constant_down_s=0.03, thrust_coefficient_n_s2=1e-5
    )
    time = np.arange(100, dtype=np.float64) * 0.004
    commands = (np.array([0.0, 0.1, 0.2]), np.array([[100.0], [200.0], [100.0]]))
    speed = np.sqrt(rotor_thrust(time, commands, motors)[:, 0] / 1e-5)
    np.testing.assert_allclose(speed[:25], 100)
    # One time constant after the step, 63% of the way (mean of 118–122 ms).
    assert speed[30] == pytest.approx(200 - 100 * np.exp(-22 / 20), abs=2)
    assert speed[57] == pytest.approx(100 + 100 * np.exp(-30 / 30), abs=2)


def test_a_flight_without_recording_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="record_model_check.json"):
        load_signals(tmp_path, 1.0)


def test_a_recorded_drive_gives_the_motion_seen_from_above(tmp_path: Path) -> None:
    """A car in a left circle: 10 m/s forward, 0.5 rad/s, for 4 s."""
    vehicle = nominal_wheeled("car")
    settings = {"robot": {"kind": "car"}}
    context = synthetic_context(wheeled=vehicle)
    recorder = ReplayRecorder(
        tmp_path / "replay.jsonl", "light", settings, context, 6867.0
    )
    wheels = []
    for k in range(2001):
        time, yaw = k * 0.002, k * 0.001
        recorder.on_truth(
            round(time * 1e9),
            [20 * np.sin(yaw), 20 * (1 - np.cos(yaw)), 0.4],
            [10 * np.cos(yaw), 10 * np.sin(yaw), 0],
            [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)],
            (np.zeros(3), np.zeros(3)),
        )
        if k % 10 == 0:
            angles, force = [0.1, 0.12, 0, 0], [0, 0, time, time]
            wheels.append(dict(time=time, steer_rad=angles, longitudinal_n=force))
    recorder.close()
    (tmp_path / "wheels.jsonl").write_text(
        "".join(json.dumps(w) + "\n" for w in wheels)
    )
    context, drive = load_signals(tmp_path, 1.0)
    assert context.wheeled == vehicle
    np.testing.assert_allclose(np.diff(drive.time_s), 0.02)
    np.testing.assert_allclose(
        drive.values["velocity_body"], [[10, 0]] * 150, atol=1e-9
    )
    np.testing.assert_allclose(drive.values["yaw_rate"], 0.5, atol=1e-6)
    np.testing.assert_allclose(drive.values["yaw"][:, 0], drive.time_s / 2, atol=1e-9)
    np.testing.assert_allclose(drive.values["steering"], 0.11)
    # Two wheels push; the mean of an interval is its middle.
    middle = 2 * (drive.time_s[:-1] + 0.01)
    np.testing.assert_allclose(drive.values["wheel_force"][:-1, 0], middle)
    assert default_model(context) == CAR_MODEL
