"""Clean-up failures are reported without stopping the remaining steps."""

import pytest

from robotlab.experiments.common.gazebo_helpers import reported_shutdown_step


def test_failed_step_is_reported_and_does_not_raise(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with reported_shutdown_step("stop the motors"):
        raise RuntimeError("publisher closed")
    printed = capsys.readouterr().out
    assert "could not stop the motors" in printed
    assert "publisher closed" in printed


def test_successful_step_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    with reported_shutdown_step("stop the motors"):
        pass
    assert capsys.readouterr().out == ""


def test_interrupts_are_not_swallowed() -> None:
    with pytest.raises(KeyboardInterrupt), reported_shutdown_step("stop the motors"):
        raise KeyboardInterrupt
