"""The car model: directions, forces by hand, and which robots it is for."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("casadi")

from robotlab.dynamics.car import car_model  # noqa: E402
from robotlab.dynamics.model import DynamicsModel  # noqa: E402
from robotlab.simulation.wheeled.tyre import magic_formula  # noqa: E402
from robotlab.testing.plugins import nominal_wheeled, synthetic_context  # noqa: E402

CAR = nominal_wheeled("car")
WEIGHT_N = CAR.mass_kg * 9.81


def _model() -> DynamicsModel:
    return car_model(synthetic_context(wheeled=CAR))


def _rates(
    speed: float, steering: float = 0.0, force_n: float = 0.0, yaw: float = 0.0
) -> dict[str, np.ndarray]:
    model = _model()
    x = model.state(position=[0, 0], yaw=yaw, velocity_body=[speed, 0], yaw_rate=0)
    return model.split(model.derivative(x, [steering, force_n]))


def test_driving_braking_and_drag() -> None:
    drag_n = 0.5 * CAR.aero.air_density_kg_m3 * CAR.aero.drag_area_m2 * 20**2
    for force_n in (2000.0, -2000.0):
        ahead = _rates(20.0, force_n=force_n)["velocity_body"]
        np.testing.assert_allclose(
            ahead, [(force_n - drag_n) / CAR.mass_kg, 0], atol=1e-5
        )


def test_position_moves_where_the_car_points() -> None:
    np.testing.assert_allclose(
        _rates(3.0, yaw=np.pi / 2)["position"], [0, 3], atol=1e-9
    )


def test_steering_left_turns_left_with_the_force_of_the_front_tyres() -> None:
    steering, speed = 0.02, 20.0
    rates = _rates(speed, steering)
    x = CAR.hub_positions_m()[:, 0]
    front_m, rear_m = x.max(), -x.min()
    down = 0.5 * CAR.aero.air_density_kg_m3 * CAR.aero.downforce_area_m2 * speed**2
    load = WEIGHT_N * rear_m / (front_m + rear_m)
    load += CAR.aero.downforce_front_fraction * down
    side = CAR.tyre.friction_lateral * load
    side *= float(magic_formula(CAR.tyre.lateral, np.tan(steering)))
    turning = front_m * side * np.cos(steering) / CAR.inertia_kg_m2[2]
    assert rates["yaw_rate"][0] == pytest.approx(turning, rel=2e-3)
    assert rates["yaw_rate"][0] > 0 and rates["velocity_body"][1] > 0


def test_accelerating_and_braking_change_the_grip_of_the_front() -> None:
    turning = {f: _rates(20.0, 0.02, f)["yaw_rate"][0] for f in (-1500.0, 0.0, 3000.0)}
    # Braking moves weight to the front tyres, accelerating takes it away.
    assert turning[-1500.0] > turning[0.0] > turning[3000.0]


def test_a_steady_curve_and_standstill_are_well_defined() -> None:
    model = _model()
    x = model.state(position=[0, 0], yaw=0, velocity_body=[15, 0], yaw_rate=0)
    for _ in range(300):
        x = model.step(x, [0.05, 200.0], 0.01)
    parts = model.split(x)
    # Nearly the curve that the wheels point to, v / R = v tan(steering) / L.
    ideal = parts["velocity_body"][0] * np.tan(0.05) / CAR.wheelbase_m
    assert parts["yaw_rate"][0] == pytest.approx(ideal, rel=0.25)
    a, b = model.linearize(np.zeros(6), np.zeros(2))
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_only_for_robots_that_steer_with_the_front_wheels() -> None:
    for wheeled in (nominal_wheeled("rover"), nominal_wheeled("tractor"), None):
        with pytest.raises(ValueError, match="front wheels only"):
            car_model(synthetic_context(wheeled=wheeled))


def test_front_wheel_drive_leaves_the_rear_its_grip() -> None:
    """A car sliding to the left is held back by its rear tyres; driving with
    them costs grip, driving with the front ones does not."""
    front_driven = replace(
        CAR, wheels=tuple(replace(w, driven=w.steered) for w in CAR.wheels)
    )
    pull = {}
    for name, vehicle in (("rear", CAR), ("front", front_driven)):
        model = car_model(synthetic_context(wheeled=vehicle))
        x = model.state(position=[0, 0], yaw=0, velocity_body=[20, 1], yaw_rate=0)
        pull[name] = model.derivative(x, [np.arctan(1 / 20), 4000.0])[4]
    assert pull["front"] < pull["rear"] < 0
