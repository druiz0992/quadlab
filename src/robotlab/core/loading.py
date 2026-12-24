"""Load a class named in a settings file, for example ``"mypkg.filters:MyFilter"``."""

import importlib
from typing import Any


def load_object(spec: str, what: str = "Algorithm") -> Any:
    """Import ``package.module:Class`` (or ``package.module:Class.factory``).

    ``what`` names the kind of thing in error messages. Raises ValueError with
    the reason: wrong format, a module that can't be imported, or a missing
    name.
    """
    module_name, _, path = spec.partition(":")
    if not module_name or not path:
        raise ValueError(f"{what} {spec!r} must be 'package.module:Class'")
    try:
        target: Any = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(
            f"Cannot import {what.lower()} module {module_name!r}: {error}"
        ) from error
    try:
        for attribute in path.split("."):
            target = getattr(target, attribute)
    except AttributeError:
        raise ValueError(f"{module_name} has no class {path!r}") from None
    return target
