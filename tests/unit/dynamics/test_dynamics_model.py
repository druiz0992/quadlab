"""DynamicsModel: numbers, derivatives, steps, and clear errors."""

from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are
from scipy.spatial.transform import Rotation

ca = pytest.importorskip("casadi")

from robotlab.core.algorithms import AlgorithmContext  # noqa: E402
from robotlab.core.measurements import GpsReading  # noqa: E402
from robotlab.core.vehicle import DEFAULT_DRONE  # noqa: E402
from robotlab.dynamics import DynamicsModel  # noqa: E402
from robotlab.dynamics.examples.pendulum import pendulum_model  # noqa: E402
from robotlab.dynamics.multirotor import multirotor_model  # noqa: E402

CONTEXT = AlgorithmContext(GpsReading(40, -3, 650), DEFAULT_DRONE)
HOVER_N = np.full(4, DEFAULT_DRONE.mass * 9.81 / 4)


def _moving_drone() -> tuple[DynamicsModel, np.ndarray, np.ndarray]:
    model = multirotor_model(CONTEXT)
    x = model.state(
        position=[1, 2, 3],
        velocity=[1.0, -0.5, 0.3],
        attitude=Rotation.from_euler("ZYX", [0.7, 0.3, -0.2]).as_quat(),
        body_rates=[0.4, -0.3, 0.8],
    )
    return model, x, np.array([3.0, 4.0, 3.5, 4.2])


def _numerical_jacobian(f: Any, z: np.ndarray, h: float = 1e-6) -> np.ndarray:
    columns = [(f(z + h * e) - f(z - h * e)) / (2 * h) for e in np.eye(len(z))]
    return np.array(columns).T


def test_pendulum_linearization_matches_the_formula_by_hand() -> None:
    a, b = pendulum_model(1.0, 0.5, 0.05).linearize([np.pi, 0], [0])
    np.testing.assert_allclose(a, [[0.0, 1.0], [9.81 / 0.5, -0.05 / 0.25]], atol=1e-12)
    np.testing.assert_allclose(b, [[0], [4]])


def test_jacobians_and_second_derivatives_match_numerical_ones() -> None:
    model, x, u = _moving_drone()
    a, b = model.linearize(x, u)
    np.testing.assert_allclose(
        a, _numerical_jacobian(lambda z: model.derivative(z, u), x), atol=1e-7
    )
    np.testing.assert_allclose(
        b, _numerical_jacobian(lambda z: model.derivative(x, z), u), atol=1e-7
    )

    def stacked(z: np.ndarray) -> np.ndarray:
        return np.hstack(model.linearize(z[:13], z[13:])).ravel()

    expected = _numerical_jacobian(stacked, np.concatenate([x, u]))
    np.testing.assert_allclose(
        model.second_derivatives(x, u), expected.reshape(13, 17, 17), atol=1e-6
    )


def test_step_matches_an_accurate_integration() -> None:
    model, x, u = _moving_drone()
    exact = solve_ivp(
        lambda _, z: model.derivative(z, u), (0, 0.02), x, rtol=1e-11, atol=1e-12
    ).y[:, -1]
    after = model.step(x, u, 0.02)
    np.testing.assert_allclose(after, exact, atol=1e-7)
    assert np.linalg.norm(model.split(after)["attitude"]) == pytest.approx(1, abs=1e-15)


def test_error_linearization_predicts_how_a_small_error_grows() -> None:
    model, x, u = _moving_drone()
    a, b = model.linearize_error(x, u)
    assert a.shape == (12, 12) and b.shape == (12, 4)

    def error_after(e: np.ndarray, dt: float) -> np.ndarray:
        """The error between a disturbed and an undisturbed drone."""
        q = Rotation.from_quat(x[6:10]) * Rotation.from_rotvec(e[6:9])
        disturbed = np.concatenate([x[:6] + e[:6], q.as_quat(), x[10:] + e[9:]])
        reference, moved = model.step(x, u, dt), model.step(disturbed, u, dt)
        turn = Rotation.from_quat(reference[6:10]).inv() * Rotation.from_quat(
            moved[6:10]
        )
        plain = moved - reference
        return np.concatenate([plain[:6], turn.as_rotvec(), plain[10:]])

    dt = 1e-4
    transition = _numerical_jacobian(lambda e: error_after(e, dt), np.zeros(12), 1e-5)
    np.testing.assert_allclose((transition - np.eye(12)) / dt, a, atol=5e-3)


def test_hover_is_balanced_and_lqr_can_be_solved_on_the_error_form() -> None:
    model = multirotor_model(CONTEXT)
    x = model.state(
        position=[0, 0, 1], velocity=[0] * 3, attitude=[0, 0, 0, 1], body_rates=[0] * 3
    )
    np.testing.assert_allclose(model.derivative(x, HOVER_N), 0, atol=1e-12)
    a, b = model.linearize_error(x, HOVER_N)
    p = solve_continuous_are(a, b, np.eye(12), np.eye(4))
    assert np.linalg.eigvals(a - b @ b.T @ p).real.max() < 0


def test_rotor_numbering_gives_the_expected_turns() -> None:
    model = multirotor_model(CONTEXT)
    x = model.state(
        position=[0, 0, 1], velocity=[0] * 3, attitude=[0, 0, 0, 1], body_rates=[0] * 3
    )

    def turning(more: list[int]) -> np.ndarray:
        u = HOVER_N.copy()
        u[more] += 0.5
        return model.split(model.derivative(x, u))["body_rates"]

    assert turning([0, 3])[0] > 0  # left rotors: roll to the right
    assert turning([0, 2])[1] < 0  # front rotors: nose up
    assert turning([2, 3])[2] > 0  # clockwise propellers: turn counterclockwise


def test_step_function_serves_as_the_limits_of_an_optimisation() -> None:
    """The example of docs/12_dynamics.md: bring a pendulum to 0.5 rad."""
    model = pendulum_model()
    step = model.step_function(0.05)
    problem = ca.Opti()
    x, u = problem.variable(2, 21), problem.variable(1, 20)
    for k in range(20):
        problem.subject_to(x[:, k + 1] == step(x[:, k], u[:, k]))
    problem.subject_to(x[:, 0] == [0, 0])
    problem.subject_to(x[:, 20] == [0.5, 0])
    problem.subject_to(problem.bounded(-3, ca.vec(u), 3))
    problem.minimize(ca.sumsqr(u))
    problem.solver("ipopt", {"print_time": 0}, {"print_level": 0, "sb": "yes"})
    solution = problem.solve()
    state = np.zeros(2)
    for torque in np.atleast_1d(solution.value(u)):
        state = model.step(state, [torque], 0.05)
    np.testing.assert_allclose(state, [0.5, 0], atol=1e-6)


@pytest.mark.parametrize(
    "rates, message",
    [
        ({"a": 0}, "one rate per state"),
        ({"a": 0, "b": 0, "c": 0}, "one rate per state"),
        ({"a": [0, 0], "b": 0}, "shape"),
    ],
)
def test_wrong_formulas_are_explained(rates: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DynamicsModel({"a": 1, "b": 1}, {"u": 1}, lambda x, u: rates)


def test_wrong_vectors_and_names_are_explained() -> None:
    model = pendulum_model()
    with pytest.raises(ValueError, match="2 finite numbers"):
        model.derivative([0, 0, 0], [0])
    with pytest.raises(ValueError, match="2 finite numbers"):
        model.derivative([0, np.nan], [0])
    with pytest.raises(ValueError, match="Give every state"):
        model.state(angle=0)
    with pytest.raises(ValueError, match="dt_s"):
        model.step([0, 0], [0], 0.0)
    with pytest.raises(ValueError, match="4 values"):
        DynamicsModel({"q": 3}, {"u": 3}, lambda x, u: {"q": u.u}, quaternions=("q",))
