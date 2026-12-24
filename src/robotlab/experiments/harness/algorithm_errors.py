"""Clear messages when a controller or estimator goes wrong.

Every call from a mission into an algorithm stands in a ``calling`` block::

    with calling("controller", controller, sim_time_ns, state=state):
        thrust = controller.update_attitude(state)

If it fails, ``AlgorithmError`` says which class failed, at which simulation
time, in which file and line, and what it was given. ``wrong_result`` makes
the same message for a result that can't be used, such as ``nan``.

``AlgorithmError`` is a RuntimeError and not a ValueError: the commands show
a ValueError as a mistake in the options, without file and line.
"""

from dataclasses import fields, is_dataclass
import inspect
import traceback
from types import TracebackType
from typing import Any

import numpy as np

# Longer arrays (covariances, pictures) are shown by their shape only.
MAX_SHOWN_VALUES = 16
INSTALLED_PACKAGES = "site-packages"


class AlgorithmError(RuntimeError):
    """An algorithm failed or returned something unusable (module docs)."""


class calling:
    """Block around one call into ``algorithm`` (module docs).

    ``role`` is "controller" or "estimator"; ``given`` are the arguments to
    show. Only errors are touched: Ctrl-C and other interruptions pass.
    """

    def __init__(
        self, role: str, algorithm: Any, sim_time_ns: int, **given: Any
    ) -> None:
        self._role, self._algorithm = role, algorithm
        self._sim_time_ns, self._given = sim_time_ns, given

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if not isinstance(error, Exception) or isinstance(error, AlgorithmError):
            return
        raise AlgorithmError(
            _message(
                f"{_title(self._role, self._algorithm)} failed at "
                f"{self._sim_time_ns * 1e-9:.3f} s: {_described(error)}",
                _where(trace),
                self._given,
            )
        ) from error


class building:
    """Block around the construction of the algorithm ``spec``.

    A ValueError that the code raises itself, with a ``raise`` statement, is
    about the options ("unknown option") and passes unchanged. Any other
    error is a bug in the constructor and becomes an ``AlgorithmError``.
    """

    def __init__(self, role: str, spec: str) -> None:
        self._role, self._spec = role, spec

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if not isinstance(error, Exception) or isinstance(error, AlgorithmError):
            return
        if isinstance(error, ValueError) and _raised_on_purpose(trace):
            return
        raise AlgorithmError(
            _message(
                f"The {self._role} {self._spec} can't be created: {_described(error)}",
                _where(trace),
                {},
            )
        ) from error


def wrong_result(
    role: str, algorithm: Any, method: str, sim_time_ns: int, problem: str, **given: Any
) -> AlgorithmError:
    """The error for a result of ``algorithm.method`` that can't be used."""
    return AlgorithmError(
        _message(
            f"{_title(role, algorithm)} gave a wrong result at "
            f"{sim_time_ns * 1e-9:.3f} s: {method} {problem}",
            _definition(algorithm, method),
            given,
        )
    )


def _title(role: str, algorithm: Any) -> str:
    """The class to name: the filter itself, not the parts around it."""
    for attribute in ("estimator", "node", "filter"):
        algorithm = getattr(algorithm, attribute, algorithm)
    return f"The {role} {type(algorithm).__name__}"


def _described(error: Exception) -> str:
    return "".join(traceback.format_exception_only(error)).strip()


def _message(title: str, where: str, given: dict[str, Any]) -> str:
    parts = [title]
    if where:
        parts.append(f"Where:\n{where}")
    shown = [line for name, value in given.items() for line in _shown(name, value)]
    if shown:
        parts.append("It was given:\n" + "\n".join(f"  {line}" for line in shown))
    return "\n\n".join(parts)


def _frames(trace: TracebackType | None) -> traceback.StackSummary:
    """The calls below the ``with`` block, which is the first entry."""
    return traceback.StackSummary.from_list(traceback.extract_tb(trace)[1:])


def _where(trace: TracebackType | None) -> str:
    """The calls that led to the error, the last one deepest."""
    return "".join(_frames(trace).format()).rstrip()


def _raised_on_purpose(trace: TracebackType | None) -> bool:
    frames = _frames(trace) or traceback.extract_tb(trace)
    last = frames[-1]
    return INSTALLED_PACKAGES not in last.filename and (last.line or "").startswith(
        "raise"
    )


def _definition(algorithm: Any, method: str) -> str:
    """File and line of the method, in the form that editors can open."""
    function = getattr(type(algorithm), method, None)
    if function is None:
        return ""
    try:
        path = inspect.getsourcefile(function)
        line = inspect.getsourcelines(function)[1]
    except (TypeError, OSError):
        return ""  # no Python source, for example a compiled class
    return f'  File "{path}", line {line}, in {method}'


def _shown(name: str, value: Any) -> list[str]:
    """``name = value`` lines; one per field for a dataclass."""
    if is_dataclass(value) and not isinstance(value, type):
        return [
            line
            for field in fields(value)
            for line in _shown(f"{name}.{field.name}", getattr(value, field.name))
        ]
    if isinstance(value, np.ndarray):
        if value.size > MAX_SHOWN_VALUES:
            return [f"{name} = array of shape {value.shape}"]
        value = np.array2string(value, precision=4, suppress_small=True)
    return [f"{name} = {value}"]
