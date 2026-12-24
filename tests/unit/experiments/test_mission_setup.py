"""Steps shared by drone and wheeled missions, and the drone's run checks."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robotlab.experiments.common.mission_setup import (
    build_powertrain,
    preview_only,
    recorder_headless,
    report_results,
    run_loop,
)
from robotlab.experiments.multirotor.mission_parts import _current_wind
from robotlab.experiments.multirotor.mission_run import (
    check_sensor_data,
    check_velocity_mode,
)
from robotlab.experiments.run import GazeboConfig, run
from robotlab.experiments.wheeled.opponent_parts import opponent_period_ns
from robotlab.simulation.gazebo.config import load_drone_config

HEALTH: dict[str, Any] = {"verdict": "ok", "findings": []}


class FakeLoop:
    """Stands in for a mission loop; ``error`` is raised by ``run``."""

    def __init__(self, summary: dict | None, error: BaseException | None) -> None:
        self.summary = summary
        self._error = error

    def run(self) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        assert self.summary is not None
        return self.summary


def test_preview_only_prints_the_generated_world(capsys):
    world = Path("somewhere/world.sdf")
    assert preview_only(GazeboConfig(generate_only=True), world)
    assert capsys.readouterr().out.strip() == str(world)
    assert not preview_only(GazeboConfig(), world)


def test_editing_needs_a_window():
    with pytest.raises(ValueError, match="desktop window"):
        preview_only(GazeboConfig(edit=True, headless=True), Path("world.sdf"))


@pytest.mark.parametrize(
    "options, headless",
    [
        (dict(), False),
        (dict(headless=True), True),
        (dict(headless=True, rerun=True), False),
        (dict(headless=True, keyboard=True), False),
    ],
)
def test_recorder_window(options, headless):
    assert recorder_headless(GazeboConfig(**options)) is headless


def test_run_loop_returns_the_summary_without_printing(capsys):
    summary = {"health": HEALTH}
    assert run_loop(FakeLoop(summary, None), Path("out")) is summary
    assert capsys.readouterr().out == ""


def test_failed_run_points_to_its_results(capsys):
    loop = FakeLoop({"health": HEALTH}, RuntimeError("motor on fire"))
    with pytest.raises(RuntimeError, match="motor on fire"):
        run_loop(loop, Path("out"))
    assert capsys.readouterr().out == "Results: out\nHealth: ok\n"


def test_run_that_fails_before_its_summary_prints_nothing(capsys):
    with pytest.raises(KeyboardInterrupt):
        run_loop(FakeLoop(None, KeyboardInterrupt()), Path("out"))
    assert capsys.readouterr().out == ""


def test_report_results(capsys):
    report_results(Path("out"), "Messages: 3", HEALTH)
    assert capsys.readouterr().out == "Results: out\nMessages: 3\nHealth: ok\n"


def test_velocity_mode_rejects_rotor_models():
    config = load_drone_config()
    check_velocity_mode(config.data, build_powertrain(config, None))
    config.data["fixed_wing"]["enabled"] = True
    with pytest.raises(ValueError, match="fixed_wing"):
        check_velocity_mode(config.data, build_powertrain(config, None))
    config.data["battery"]["enabled"] = True
    with pytest.raises(ValueError, match="battery"):
        check_velocity_mode(config.data, build_powertrain(config, None))


def test_silent_sensor_is_reported():
    sensors = load_drone_config().data["sensors"]
    enabled = {k for k, v in sensors.items() if v.get("enabled")}
    parts = SimpleNamespace(output=Path("out"))
    loop: Any = SimpleNamespace(counts=Counter(enabled | {"odometry"}), parts=parts)
    check_sensor_data(sensors, loop)
    del loop.counts["imu"]
    with pytest.raises(RuntimeError, match=r"\['imu'\].*gazebo.log"):
        check_sensor_data(sensors, loop)


def test_current_wind_prefers_the_latest_command():
    wind = {"enabled": True, "velocity_enu_mps": [1.0, 2.0, 0.0]}
    np.testing.assert_array_equal(_current_wind(wind, None), [1, 2, 0])
    command: Any = SimpleNamespace(velocity_enu_mps=(3.0, 0.0, 0.0))
    np.testing.assert_array_equal(_current_wind(wind, command), [3, 0, 0])
    np.testing.assert_array_equal(
        _current_wind({**wind, "enabled": False}, None), [0, 0, 0]
    )


def test_opponent_messages_follow_their_mode():
    settings = load_drone_config(robot="car").data
    opponents = settings["ground_vehicle"]["opponents"]
    settings["control"]["odometry_rate_hz"] = 500.0
    opponents.update(mode="dynamic", update_rate_hz=50.0)
    assert opponent_period_ns(settings) == 2e6
    opponents["mode"] = "kinematic"
    assert opponent_period_ns(settings) == 2e7


@pytest.mark.parametrize("shown", [dict(), dict(headless=True, rerun=True)])
def test_a_shown_recording_cannot_be_turned_off(shown):
    with pytest.raises(ValueError, match="--no-recording needs --headless"):
        run(GazeboConfig(recording=False, **shown))
