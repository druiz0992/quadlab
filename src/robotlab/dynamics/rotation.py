"""Formulas for rotations, for use inside a ``DynamicsModel``.

Quaternions are (x, y, z, w) and rotate body vectors into world coordinates.
They must have length 1. Turn rates are in body axes, in rad/s.
"""

from typing import Any

from .model import require_casadi


def rotate(quaternion: Any, vector_body: Any) -> Any:
    """The body vector in world coordinates: v + 2 q_v × (q_v × v + q_w v)."""
    ca = require_casadi()
    axis, w = quaternion[:3], quaternion[3]
    return vector_body + 2 * ca.cross(
        axis, ca.cross(axis, vector_body) + w * vector_body
    )


def rotate_back(quaternion: Any, vector_world: Any) -> Any:
    """The world vector in body coordinates (the inverse of ``rotate``)."""
    ca = require_casadi()
    return rotate(ca.vertcat(-quaternion[:3], quaternion[3]), vector_world)


def quaternion_rate(quaternion: Any, body_rates: Any) -> Any:
    """How fast the quaternion changes: q_dot = ½ q ⊗ (ω, 0)."""
    ca = require_casadi()
    axis, w = quaternion[:3], quaternion[3]
    return 0.5 * ca.vertcat(
        w * body_rates + ca.cross(axis, body_rates), -ca.dot(axis, body_rates)
    )
