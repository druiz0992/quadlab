"""A recorder that records nothing, for ``--no-recording``."""

from collections.abc import Callable
from typing import Any


class NullRecorder:
    """Accepts the calls of every recorder (``log...``, ``add_obstacle``,
    ``remove_obstacle``, ``close``) and ignores them. Other names raise
    AttributeError, so a typing mistake is still noticed."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        if name.startswith("log") or name in (
            "add_obstacle",
            "remove_obstacle",
            "close",
        ):
            return _ignore
        raise AttributeError(f"recorders have no {name!r}")


def _ignore(*args: Any, **kwargs: Any) -> None:
    """Do nothing."""
