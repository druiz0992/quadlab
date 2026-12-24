"""The controller made of three replaceable parts."""

from typing import Any

import numpy as np
import pytest

from robotlab.control.cascade import AttitudeSetpoint, CascadedController, Wrench
from robotlab.control.interface import ControlState
from robotlab.control.manual import ManualRotorController
from robotlab.control.requests import FlightCommand
from robotlab.testing.plugins import check_controller, synthetic_context

INTEGRAL = "robotlab.control.examples.integral_position_loop:IntegralPositionLoop"


def state(time_s: float = 0.0, position=(0, 0, 1)) -> ControlState:
    return ControlState(
        round(time_s * 1e9),
        np.array(position, float),
        np.array([0.1, 0.0, -0.1]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.05, -0.02, 0.01]),
    )


def test_built_in_parts_fly_like_the_manual_controller():
    context = synthetic_context()
    parts = CascadedController(context, {})
    manual = ManualRotorController(context)
    request = FlightCommand(1.0, 0.3, 0.2)
    for step in range(20):
        now = state(step * 0.02, (0.1 * step, 0, 1))
        for controller in (parts, manual):
            controller.update_position(now, request, 0.02)
        np.testing.assert_array_equal(
            parts.update_attitude(now), manual.update_attitude(now)
        )


class FixedTilt:
    """A position loop that always wants to hover level."""

    setpoint_m = None

    def __init__(self, context: Any, options: Any) -> None:
        self.options = options

    def update(self, state: Any, request: Any, dt_s: float) -> AttitudeSetpoint:
        return AttitudeSetpoint(np.array([0, 0, 9.81]), np.eye(3))

    def allow_landing(self) -> None: ...


class SpyAttitudeLoop:
    """Remembers the time steps it was given."""

    def __init__(self, context: Any, options: Any) -> None:
        self.steps: list[float] = []

    def update(self, state: Any, setpoint: Any, dt_s: float) -> Wrench:
        self.steps.append(dt_s)
        return Wrench(15.0, np.zeros(3))


def test_one_part_can_be_replaced():
    here = __name__
    controller = CascadedController(
        synthetic_context(),
        {
            "position_loop": f"{here}:FixedTilt",
            "position_loop_options": {"a": 1},
            "attitude_loop": f"{here}:SpyAttitudeLoop",
        },
    )
    controller.update_position(state(), FlightCommand(), 0.02)
    for time_s in (0.0, 0.004, 0.01):
        thrusts = controller.update_attitude(state(time_s))
    assert thrusts.sum() == pytest.approx(15.0) and not controller.saturated
    summary = controller.summary()
    assert summary["position_loop"]["part"] == "FixedTilt"
    assert summary["mixer"]["part"] == "LeastSquaresMixer"
    assert controller.attitude_loop.steps == pytest.approx([0, 0.004, 0.006])


@pytest.mark.parametrize(
    "options, message",
    [
        ({"position_lop": "x:Y"}, "unknown options"),
        ({"mixer": f"{__name__}:FixedTilt"}, "does not implement Mixer"),
        ({"mixer": "nowhere:X"}, "Cannot import"),
    ],
)
def test_wrong_parts_are_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        CascadedController(synthetic_context(), options)


def test_attitude_before_position_is_an_error():
    with pytest.raises(RuntimeError, match="update_position must run"):
        CascadedController(synthetic_context(), {}).update_attitude(state())


def test_integral_example_leans_against_a_constant_error():
    check_controller(CascadedController, {"position_loop": INTEGRAL})
    controller = CascadedController(synthetic_context(), {"position_loop": INTEGRAL})
    controller.update_position(state(), FlightCommand(), 0.02)
    for _ in range(100):  # pushed 0.5 m to the side, and held there
        controller.update_position(state(0, (0.5, 0, 1)), FlightCommand(), 0.02)
    integral = controller.summary()["position_loop"]["summary"]["integral_mps2"]
    assert integral[0] == pytest.approx(-0.5, abs=0.01)
