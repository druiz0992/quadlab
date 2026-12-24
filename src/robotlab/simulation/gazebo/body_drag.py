"""Apply Python-computed forces and torques to a link in Gazebo.

A drone holds body drag and wing forces between two updates. There are two
ways (``body_force`` chooses):

- ``HeldBodyForce`` with RobotLab's own plugin (gazebo_plugins/body_wrench),
  which keeps only the newest message. Used when the plugin is built.
- ``PersistentBodyForce`` with Gazebo's ApplyLinkWrench. Measured with gz-sim
  8: wrenches on ``/world/robotlab/wrench/persistent`` act every step and
  **accumulate** (two 1 N messages give 2 N), so each update publishes only
  the change. A +1 N then −1 N pair cancels exactly. But Gazebo keeps every
  message and adds them all up in each step: 60 s of flight at 50 Hz took
  133 s, and 30 s took 36 s.

Both are in world axes and act at the link origin, not the centre of mass
(checked with an offset inertial pose). Wheeled robots use
``BurstImpulseWrench``. It is not for drones: its short, strong push would
show up in the accelerometer.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .plugins import body_wrench_plugin_available

PERSISTENT_WRENCH_TOPIC = "/world/robotlab/wrench/persistent"
HELD_WRENCH_TOPIC = "/robotlab/body_wrench"
DRONE_LINK = "drone::base_link"


def body_force(node: Any) -> "HeldBodyForce | PersistentBodyForce":
    """The way that fits the world file, which makes the same choice."""
    if body_wrench_plugin_available():
        return HeldBodyForce(node)
    print(
        "Long flights with body drag or wings get slower and slower without "
        "RobotLab's Gazebo plugins. Build them with: robotlab-build-plugins"
    )
    return PersistentBodyForce(node)


class HeldBodyForce:
    """Force and torque on one link, held by Gazebo until the next ``set``."""

    topic = HELD_WRENCH_TOPIC

    def __init__(self, node: Any, link: str = DRONE_LINK) -> None:
        from gz.msgs10.entity_pb2 import Entity
        from gz.msgs10.entity_wrench_pb2 import EntityWrench

        self._message_type, self._link = EntityWrench, Entity.LINK
        self._publisher = node.advertise(self.topic, EntityWrench)
        self._applied = np.zeros(6)
        self._entity_name = link
        self.messages = 0

    def set(
        self, force_world_n: ArrayLike, torque_world_nm: ArrayLike | None = None
    ) -> None:
        """Make the applied wrench equal the given force (N) and torque
        (N·m, about the link origin), both in world axes."""
        torque = np.zeros(3) if torque_world_nm is None else torque_world_nm
        wrench = np.concatenate(
            (np.asarray(force_world_n, dtype=float), np.asarray(torque, dtype=float))
        )
        if np.array_equal(wrench, self._applied):
            return
        values = self._published(wrench)
        message = self._message_type()
        message.entity.name = self._entity_name
        message.entity.type = self._link
        w = message.wrench
        w.force.x, w.force.y, w.force.z = map(float, values[:3])
        w.torque.x, w.torque.y, w.torque.z = map(float, values[3:])
        if not self._publisher.publish(message):
            raise RuntimeError("Unable to publish body wrench")
        self._applied = wrench
        self.messages += 1

    def _published(self, wrench: NDArray[np.float64]) -> NDArray[np.float64]:
        """The six numbers to send so that ``wrench`` is applied."""
        return wrench

    def clear(self) -> None:
        self.set(np.zeros(3))


class PersistentBodyForce(HeldBodyForce):
    """The same through Gazebo's ApplyLinkWrench, which adds messages up."""

    topic = PERSISTENT_WRENCH_TOPIC

    def _published(self, wrench: NDArray[np.float64]) -> NDArray[np.float64]:
        return wrench - self._applied


INSTANT_WRENCH_TOPIC = "/world/robotlab/wrench"


class BurstImpulseWrench:
    """Apply a wrench held over one lockstep burst as a single-step impulse.

    Why not ``PersistentBodyForce``: persistent wrenches accumulate as separate
    entries that ApplyLinkWrench resolves every physics step, so publishing
    a delta every period makes each step slower as the run goes on
    (measured with gz-sim 8, 500 Hz wheeled-robot updates: a 6 s drive took
    30 s instead of 13 s, growing quadratically), and clearing then
    re-adding is not applied in a reliable order (the wrench was missing
    for whole steps). Instead, each period publishes one instantaneous
    wrench (``/world/robotlab/wrench``; Gazebo applies it on the next
    physics step only) scaled by the burst's step count: the first step
    receives ``steps`` times the force and the other steps none, which
    gives the same impulse as the force held for the burst and differs in
    position only at second order in the step (a 6 s, 48 m cruise agreed
    with the persistent wrench to 0.2 mm). Lockstep only: the plugin barrier
    guarantees the message is read before the burst's first step.
    """

    def __init__(
        self, node: Any, link: str, steps_per_burst: int, publisher: Any = None
    ) -> None:
        """``publisher``: an existing advertisement of the instantaneous
        wrench topic (one node can advertise a topic only once, so several
        vehicles share it); None advertises it on ``node``."""
        from gz.msgs10.entity_pb2 import Entity
        from gz.msgs10.entity_wrench_pb2 import EntityWrench

        if steps_per_burst < 1:
            raise ValueError("BurstImpulseWrench needs at least one step per burst")
        self._message_type, self._link = EntityWrench, Entity.LINK
        self.publisher = publisher or node.advertise(INSTANT_WRENCH_TOPIC, EntityWrench)
        self._publisher = self.publisher
        self._entity_name = link
        self._steps = steps_per_burst
        self.messages = 0

    def set(
        self, force_world_n: ArrayLike, torque_world_nm: ArrayLike | None = None
    ) -> None:
        """Hold force (N) and torque (N·m, about the link origin), world axes,
        for the coming burst."""
        force = self._steps * np.asarray(force_world_n, dtype=float)
        torque = self._steps * (
            np.zeros(3)
            if torque_world_nm is None
            else np.asarray(torque_world_nm, dtype=float)
        )
        message = self._message_type()
        message.entity.name = self._entity_name
        message.entity.type = self._link
        w = message.wrench
        w.force.x, w.force.y, w.force.z = map(float, force)
        w.torque.x, w.torque.y, w.torque.z = map(float, torque)
        if not self._publisher.publish(message):
            raise RuntimeError("Unable to publish wheel wrench")
        self.messages += 1

    def clear(self) -> None:
        """Nothing persists between bursts."""
