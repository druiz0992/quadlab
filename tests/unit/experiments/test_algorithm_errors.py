"""Errors in someone's algorithm must say what, when, and where."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from robotlab.core.commands import RotorSpec
from robotlab.experiments.harness.algorithm_errors import (
    AlgorithmError,
    building,
    calling,
    wrong_result,
)
from robotlab.experiments.multirotor.rotor_loop import thrust_problem

ROOT = Path(__file__).parents[3]


@dataclass(frozen=True)
class State:
    position_m: np.ndarray
    covariance: np.ndarray


STATE = State(np.array([1.0, 2.0, 3.00001]), np.eye(15))


class MyLqr:
    def update_attitude(self, state: State) -> np.ndarray:
        gain = np.ones((4, 12))
        return gain @ np.zeros(13)  # the bug


def _message(algorithm: Any) -> str:
    with pytest.raises(AlgorithmError) as caught:
        with calling("controller", algorithm, 2_020_000_000, state=STATE):
            algorithm.update_attitude(STATE)
    return str(caught.value)


def test_a_failing_call_names_class_time_line_and_inputs() -> None:
    message = _message(MyLqr())
    assert "The controller MyLqr failed at 2.020 s: ValueError: matmul" in message
    assert re.search(r'File ".*test_algorithm_errors.py", line \d+, in upd', message)
    assert "return gain @ np.zeros(13)" in message
    assert "_message" not in message  # only the algorithm's own calls
    assert "state.position_m = [1. 2. 3.]" in message
    assert "state.covariance = array of shape (15, 15)" in message


def test_the_innermost_filter_is_named() -> None:
    class Wrapper:
        def __init__(self) -> None:
            self.filter = MyLqr()

        def update_attitude(self, state: State) -> np.ndarray:
            return self.filter.update_attitude(state)

    assert "The controller MyLqr failed" in _message(Wrapper())


def test_only_errors_are_changed() -> None:
    with pytest.raises(KeyboardInterrupt):
        with calling("controller", MyLqr(), 0):
            raise KeyboardInterrupt
    first = AlgorithmError("first")
    with pytest.raises(AlgorithmError) as caught:
        with calling("controller", MyLqr(), 0):
            raise first
    assert caught.value is first


def test_a_constructor_may_refuse_options_but_not_crash() -> None:
    def refuse() -> None:
        raise ValueError("unknown option 'gian'")

    with pytest.raises(ValueError, match="gian") as caught:
        with building("controller", "my:Lqr"):
            refuse()
    assert not isinstance(caught.value, AlgorithmError)
    # LinAlgError is a ValueError as well, but nobody meant to raise it here.
    with pytest.raises(AlgorithmError, match="my:Lqr can't be created: .*Singular"):
        with building("controller", "my:Lqr"):
            np.linalg.inv(np.zeros((3, 3)))


def test_a_wrong_result_points_to_the_method() -> None:
    error = wrong_result("controller", MyLqr(), "update_attitude", 0, "returned x")
    assert "MyLqr gave a wrong result at 0.000 s: update_attitude returned x" in str(
        error
    )
    assert "test_algorithm_errors.py" in str(error)


@pytest.mark.parametrize(
    "thrust, problem",
    [
        ([1, 2, 3, 4], None),
        ([0, 8.5, 0, 8.5], None),
        ([1, 2, 3], "one thrust per rotor .4 numbers"),
        ([[1, 2, 3, 4]], r"shape \(1, 4\)"),
        ([1, 2, 3, np.nan], "not all finite"),
        ([1, 2, 3, -0.1], "0 to 8.5 N.*np.clip"),
        ([1, 2, 3, 9], "0 to 8.5 N.*np.clip"),
    ],
)
def test_unusable_thrusts_are_explained(thrust: Any, problem: str | None) -> None:
    rotors = [
        RotorSpec(str(i), i, (0, 0, 0), (0, 0, 1), "ccw", 8.5, 1e-5) for i in range(4)
    ]
    result = thrust_problem(np.array(thrust, float), rotors)
    if problem is None:
        assert result is None
    else:
        assert result is not None and re.search(problem, result)


def test_the_debug_button_names_existing_files() -> None:
    text = (ROOT / ".vscode/launch.json").read_text()
    entries = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
    for entry in entries["configurations"]:
        python = entry["python"].replace("${workspaceFolder}", str(ROOT))
        assert Path(python).is_file()
        for name in entry["args"]:
            if name.startswith(("configs/", "worlds/")):
                assert (ROOT / name).is_file(), name
    assert (ROOT / entries["inputs"][0]["default"]).is_file()
