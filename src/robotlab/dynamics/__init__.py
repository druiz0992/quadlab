"""Describe how a robot moves as formulas, and get the derivatives.

``DynamicsModel`` (model.py) turns formulas into numbers, Jacobians, second
derivatives, and simulation steps. ``rotation.py`` has the quaternion
formulas, ``multirotor.py`` a drone, ``examples/`` a pendulum to copy, and
``flight_check.py`` compares a model with a flight. Guide: docs/12_dynamics.md.

Needs CasADi: ``pip install -e '.[control]'``. It is imported only when a
model is made.
"""

from .model import DynamicsModel

__all__ = ["DynamicsModel"]
