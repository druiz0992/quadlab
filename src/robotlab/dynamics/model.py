"""One model of motion, written as formulas, with all its derivatives.

You name the states and inputs, and write ``x_dot = f(x, u)`` once::

    def formula(x, u):
        return {"angle": x.rate, "rate": u.torque - 9.81 * ca.sin(x.angle)}

    model = DynamicsModel({"angle": 1, "rate": 1}, {"torque": 1}, formula)
    A, B = model.linearize([0, 0], [0])

``x`` and ``u`` hold CasADi symbols, so the derivatives are exact. Numbers go
in and out as plain NumPy vectors, in the order in which you named the parts.

**Quaternions.** An attitude in four numbers has only three ways to turn, so
the plain Jacobian of a drone has one direction that no input can reach, and
LQR fails on it. ``linearize_error`` replaces each part listed in
``quaternions`` by a small rotation in body axes (three numbers).
"""

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from types import SimpleNamespace
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector: TypeAlias = NDArray[np.float64]
Formula: TypeAlias = Callable[[Any, Any], Mapping[str, Any]]


def require_casadi() -> Any:
    """The ``casadi`` module; RuntimeError with the install command if absent."""
    try:
        import casadi
    except ImportError as error:
        raise RuntimeError(
            "Dynamics models need CasADi: pip install -e '.[control]'"
        ) from error
    return casadi


class DynamicsModel:
    """Formulas for ``x_dot = f(x, u)`` and their derivatives (module docs).

    ``states`` and ``inputs`` map each part's name to its number of values, for
    example ``{"position": 3, "velocity": 3}``. ``formula(x, u)`` gets them by
    name (``x.position``) and returns a dictionary with the rate of change of
    every state. A part may be a list of formulas. ``quaternions`` names the
    states that are xyzw body-to-world quaternions.

    Raises ValueError for wrong names or sizes, and RuntimeError without CasADi.
    """

    def __init__(
        self,
        states: Mapping[str, int],
        inputs: Mapping[str, int],
        formula: Formula,
        *,
        quaternions: Sequence[str] = (),
    ) -> None:
        self._ca = ca = require_casadi()
        self.states, self.inputs = dict(states), dict(inputs)
        _check_sizes("state", self.states)
        _check_sizes("input", self.inputs)
        self.quaternions = tuple(quaternions)
        for name in self.quaternions:
            if self.states.get(name) != 4:
                raise ValueError(f"quaternion {name!r} must be a state of 4 values")
        x_parts = {name: ca.SX.sym(name, n) for name, n in self.states.items()}
        u_parts = {name: ca.SX.sym(name, n) for name, n in self.inputs.items()}
        self._x = ca.vertcat(*x_parts.values())
        self._u = ca.vertcat(*u_parts.values())
        rates = formula(SimpleNamespace(**x_parts), SimpleNamespace(**u_parts))
        self._x_dot = self._joined_rates(rates)
        # f(x, u) as a CasADi function, for example for the limits of an MPC.
        self.function = ca.Function(
            "x_dot", [self._x, self._u], [self._x_dot], ["x", "u"], ["x_dot"]
        )
        self._steps: dict[float, Any] = {}

    @property
    def state_size(self) -> int:
        return sum(self.states.values())

    @property
    def input_size(self) -> int:
        return sum(self.inputs.values())

    def _joined_rates(self, rates: Mapping[str, Any]) -> Any:
        """The formulas in the order of the states; ValueError if one is wrong."""
        if set(rates) != set(self.states):
            raise ValueError(
                f"The formula must return one rate per state {sorted(self.states)}, "
                f"not {sorted(rates)}"
            )
        ca = self._ca
        columns = []
        for name, size in self.states.items():
            rate = rates[name]
            if isinstance(rate, (list, tuple)):
                rate = ca.vertcat(*rate)
            rate = ca.SX(rate)
            if rate.shape != (size, 1):
                raise ValueError(
                    f"The rate of {name!r} has shape {rate.shape}, not ({size}, 1)"
                )
            columns.append(rate)
        return ca.vertcat(*columns)

    # Vectors ---------------------------------------------------------------

    def state(self, **parts: ArrayLike) -> Vector:
        """One state vector from named parts: ``model.state(angle=0, rate=1)``."""
        return _joined("state", self.states, parts)

    def input(self, **parts: ArrayLike) -> Vector:
        """One input vector from named parts."""
        return _joined("input", self.inputs, parts)

    def split(self, x: ArrayLike) -> dict[str, Vector]:
        """The named parts of a state vector."""
        vector = _vector("state", x, self.state_size)
        ends = np.cumsum(list(self.states.values()))[:-1]
        return dict(zip(self.states, np.split(vector, ends)))

    # Numbers ---------------------------------------------------------------

    def derivative(self, x: ArrayLike, u: ArrayLike) -> Vector:
        """``x_dot``: how fast each state changes (per second)."""
        return self._evaluate(self.function, x, u)[0].ravel()

    def linearize(self, x: ArrayLike, u: ArrayLike) -> tuple[Vector, Vector]:
        """``A = df/dx`` and ``B = df/du`` at ``(x, u)``."""
        a, b = self._evaluate(self._jacobians, x, u)
        return a, b

    def linearize_error(self, x: ArrayLike, u: ArrayLike) -> tuple[Vector, Vector]:
        """``A`` and ``B`` for a small error, with three numbers per quaternion.

        The error of a quaternion is a small rotation in body axes: true =
        reference ⊗ rotation(error). Other errors are plain differences. The
        reference itself moves with ``f(x, u)``.
        """
        a, b = self._evaluate(self._error_jacobians, x, u)
        return a, b

    def second_derivatives(self, x: ArrayLike, u: ArrayLike) -> Vector:
        """Hessians: entry ``[i, j, k]`` is d²f_i / dz_j dz_k with z = (x, u)."""
        size = self.state_size + self.input_size
        stacked = self._evaluate(self._hessians, x, u)[0]
        return stacked.reshape(self.state_size, size, size)

    def step(self, x: ArrayLike, u: ArrayLike, dt_s: float) -> Vector:
        """The state ``dt_s`` seconds later, with ``u`` constant."""
        return self._evaluate(self.step_function(dt_s), x, u)[0].ravel()

    def step_function(self, dt_s: float) -> Any:
        """``step`` as a CasADi function of (x, u), for example for an MPC.

        One classic Runge-Kutta 4 step; quaternions get length 1 again. Keep
        ``dt_s`` well below the fastest motion of the model.
        """
        if not (np.isfinite(dt_s) and dt_s > 0):
            raise ValueError("dt_s must be positive")
        if dt_s not in self._steps:
            f, x, u = self.function, self._x, self._u
            k1 = f(x, u)
            k2 = f(x + dt_s / 2 * k1, u)
            k3 = f(x + dt_s / 2 * k2, u)
            k4 = f(x + dt_s * k3, u)
            after = self._normalized(x + dt_s / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            self._steps[dt_s] = self._ca.Function(
                "step", [x, u], [after], ["x", "u"], ["x_next"]
            )
        return self._steps[dt_s]

    # Symbols ---------------------------------------------------------------

    @cached_property
    def _jacobians(self) -> Any:
        ca = self._ca
        a, b = ca.jacobian(self._x_dot, self._x), ca.jacobian(self._x_dot, self._u)
        return ca.Function("jacobians", [self._x, self._u], [a, b])

    @cached_property
    def _error_jacobians(self) -> Any:
        """With x = T e: e_dot = T⁺ (A T − dT/dt) e + T⁺ B u."""
        ca = self._ca
        to_state, to_error = self._error_maps()
        a, b = ca.jacobian(self._x_dot, self._x), ca.jacobian(self._x_dot, self._u)
        turning = ca.reshape(
            ca.jtimes(ca.vec(to_state), self._x, self._x_dot), to_state.shape
        )
        a_error = to_error @ (a @ to_state - turning)
        return ca.Function(
            "error_jacobians", [self._x, self._u], [a_error, to_error @ b]
        )

    @cached_property
    def _hessians(self) -> Any:
        ca = self._ca
        z = ca.vertcat(self._x, self._u)
        rows = [
            ca.hessian(self._x_dot[i], z)[0].reshape((1, -1))
            for i in range(self.state_size)
        ]
        return ca.Function("hessians", [self._x, self._u], [ca.vertcat(*rows)])

    def _error_maps(self) -> tuple[Any, Any]:
        """T (error to state) and its left inverse T⁺, at the state ``x``.

        For q ⊗ (θ/2, 1): dq = E θ with E = ½ [q_w I + skew(q_v); −q_vᵀ], and
        EᵀE = I/4 for a unit quaternion, so E⁺ = 4 Eᵀ.
        """
        ca = self._ca
        forward, backward, start = [], [], 0
        for name, size in self.states.items():
            if name in self.quaternions:
                q = self._x[start : start + 4]
                top = q[3] * ca.SX.eye(3) + ca.skew(q[:3])
                e = 0.5 * ca.vertcat(top, -q[:3].T)
                forward.append(e)
                backward.append(4 * e.T)
            else:
                forward.append(ca.SX.eye(size))
                backward.append(ca.SX.eye(size))
            start += size
        return ca.diagcat(*forward), ca.diagcat(*backward)

    def _normalized(self, x: Any) -> Any:
        ca = self._ca
        parts, start = [], 0
        for name, size in self.states.items():
            part = x[start : start + size]
            if name in self.quaternions:
                part = part / ca.norm_2(part)
            parts.append(part)
            start += size
        return ca.vertcat(*parts)

    def _evaluate(self, function: Any, x: ArrayLike, u: ArrayLike) -> list[Vector]:
        """Dense results of a CasADi function; ValueError for a wrong vector."""
        results = function.call(
            [
                _vector("state", x, self.state_size),
                _vector("input", u, self.input_size),
            ]
        )
        return [np.array(result.full()) for result in results]


def _check_sizes(kind: str, sizes: Mapping[str, int]) -> None:
    if not sizes:
        raise ValueError(f"A model needs at least one {kind}")
    for name, size in sizes.items():
        if not name.isidentifier() or not isinstance(size, int) or size < 1:
            raise ValueError(f"{kind} {name!r}: {size!r} is not a name and a size")


def _vector(kind: str, values: Any, size: int) -> Vector:
    vector = np.asarray(values, float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"The {kind} must be {size} finite numbers")
    return vector


def _joined(
    kind: str, sizes: Mapping[str, int], parts: Mapping[str, ArrayLike]
) -> Vector:
    if set(parts) != set(sizes):
        raise ValueError(f"Give every {kind}: {sorted(sizes)}, not {sorted(parts)}")
    return np.concatenate(
        [_vector(name, np.atleast_1d(parts[name]), n) for name, n in sizes.items()]
    )
