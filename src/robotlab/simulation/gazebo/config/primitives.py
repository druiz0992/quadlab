"""Smallest checks, shared by the other config modules."""

import math
from numbers import Real
from typing import Any

Settings = dict[str, Any]


def number(
    value: Any, path: str, *, positive: bool = False, nonnegative: bool = False
) -> None:
    """Raise ValueError unless ``value`` is a finite number with that sign.

    ``path`` is the setting's name in the message. True and False are not
    accepted as numbers.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{path} must be a finite number")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"{path} must be {'positive' if positive else 'nonnegative'}")


def vector3(
    value: Any, path: str, *, positive: bool = False, nonnegative: bool = False
) -> None:
    """Raise ValueError unless ``value`` is a list of three such numbers."""
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{path} requires three numbers")
    for item in value:
        number(item, path, positive=positive, nonnegative=nonnegative)
