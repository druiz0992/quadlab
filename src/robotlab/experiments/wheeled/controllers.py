"""Choose the controller of a wheeled robot.

- ``algorithms.controller`` when set: a ``WheeledController`` class
  (``"mypkg.module:MyClass"``) or a short name from ``BUILTIN_CONTROLLERS``;
- else the keyboard driver with ``--keyboard``;
- else none: the vehicle stays parked.
"""

from typing import Any

from ...control.wheeled import WheeledController
from ...control.wheeled_keyboard import KeyboardDriver
from ...core.algorithms import AlgorithmContext
from ..harness.algorithm_errors import building
from ..harness.algorithms import load_class

BUILTIN_CONTROLLERS = {
    "keyboard": "robotlab.control.wheeled_keyboard:KeyboardDriver",
    "example": "robotlab.control.examples.speed_yaw_wheeled_controller:SpeedYawWheeledController",
    "track_follower": "robotlab.control.track_follower:TrackFollower",
}


def build_wheeled_controller(
    settings: dict[str, Any], context: AlgorithmContext, keyboard: bool
) -> Any | None:
    """The run's ``WheeledController`` (see module docs), or None.

    Raises ValueError if the class has no ``update`` method.
    """
    algorithms = settings["algorithms"]
    spec = algorithms["controller"]
    if not spec and not keyboard:
        return None
    if not spec:
        options = {
            "max_speed_mps": settings["ground_vehicle"]["keyboard"]["max_speed_mps"]
        }
        return KeyboardDriver(context, options)
    with building("controller", spec):
        controller = load_class(spec, BUILTIN_CONTROLLERS)(
            context, algorithms["controller_options"]
        )
    if not isinstance(controller, WheeledController):
        raise ValueError(f"{spec} does not implement WheeledController (update)")
    return controller
