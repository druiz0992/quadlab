"""The rule tables of the settings checks match the default settings.

A misspelled key in a table would silently do nothing, so these tests
compare the tables with ``DEFAULTS``.
"""

from collections.abc import Iterator
from typing import Any

import pytest

from robotlab.simulation.gazebo.config import DEFAULTS, load_drone_config, schema
from robotlab.simulation.gazebo.config.defaults import FREE_FORM_KEYS
from robotlab.simulation.gazebo.config.run_checks import CHECKS, check_mission


def settings(tree: dict[str, Any], prefix: str = "config") -> Iterator[tuple[str, Any]]:
    """Every (full name, default) that validate_tree checks."""
    for key, default in tree.items():
        name = f"{prefix}.{key}"
        if key in FREE_FORM_KEYS | schema.SELF_VALIDATED_KEYS:
            continue
        if isinstance(default, dict):
            yield from settings(default, name)
        else:
            yield name, default


ALL_SETTINGS = dict(settings(DEFAULTS))
ALL_KEYS = {name.rpartition(".")[2] for name in ALL_SETTINGS}


@pytest.mark.parametrize(
    "table",
    [
        "SIGNED_SCALAR_KEYS",
        "NONNEGATIVE_SCALAR_KEYS",
        "NONNEGATIVE_VECTOR_KEYS",
        "POSITIVE_VECTOR_KEYS",
        "INTEGER_KEYS",
        "MATRIX_KEYS",
        "NUMBER_OR_WORD_KEYS",
        "LIST_VALIDATORS",
    ],
)
def test_every_key_in_a_table_is_a_setting(table: str) -> None:
    assert set(getattr(schema, table)) - ALL_KEYS == set()


def test_sign_tables_do_not_contradict_each_other() -> None:
    assert not schema.SIGNED_SCALAR_KEYS & schema.NONNEGATIVE_SCALAR_KEYS
    assert not schema.POSITIVE_VECTOR_KEYS & schema.NONNEGATIVE_VECTOR_KEYS


def test_validators_by_name_point_at_real_settings() -> None:
    assert set(schema.LIST_VALIDATORS_BY_NAME) <= set(ALL_SETTINGS)


def test_every_empty_list_default_has_its_own_check() -> None:
    """Without one, validate_tree would expect three numbers."""
    empty = [name for name, default in ALL_SETTINGS.items() if default == []]
    assert empty
    for name in empty:
        key = name.rpartition(".")[2]
        assert name in schema.LIST_VALIDATORS_BY_NAME or key in schema.LIST_VALIDATORS


def test_checks_are_listed_once_and_accept_the_defaults() -> None:
    assert len(set(CHECKS)) == len(CHECKS)
    data = load_drone_config().data
    for check in CHECKS:
        check(data)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"type": "loop"}, "mission.type"),
        ({"type": "waypoints"}, "waypoints_m"),
        ({"type": "figure_eight", "yaw_mode": "path"}, "yaw_mode fixed only"),
        ({"axis": "w"}, "mission.axis"),
        ({"frequency_start_hz": 2.0, "frequency_end_hz": 1.0}, "frequency_end_hz"),
    ],
)
def test_bad_missions_are_rejected(changes: dict[str, Any], message: str) -> None:
    mission = DEFAULTS["mission"] | changes
    with pytest.raises(ValueError, match=message):
        check_mission({"mission": mission})
