"""Holding a force on the drone: what is sent, and which plugin gets it."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import pytest

from robotlab.simulation.gazebo import plugins
from robotlab.simulation.gazebo.body_drag import (
    HELD_WRENCH_TOPIC,
    PERSISTENT_WRENCH_TOPIC,
    HeldBodyForce,
    PersistentBodyForce,
    body_force,
)
from robotlab.simulation.gazebo.config import load_drone_config
from robotlab.simulation.gazebo.world import build_world


class FakeNode:
    """Records the force x and torque z of every message."""

    def __init__(self) -> None:
        self.topic = ""
        self.sent: list[tuple[float, float]] = []

    def advertise(self, topic: str, message_type: Any) -> "FakeNode":
        self.topic = topic
        return self

    def publish(self, message: Any) -> bool:
        self.sent.append((message.wrench.force.x, message.wrench.torque.z))
        return True


@pytest.fixture(autouse=True)
def fake_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gazebo's message types, so that the test needs no Gazebo."""

    def message() -> SimpleNamespace:
        wrench = SimpleNamespace(force=SimpleNamespace(), torque=SimpleNamespace())
        return SimpleNamespace(entity=SimpleNamespace(), wrench=wrench)

    modules: dict[str, dict[str, Any]] = {
        "gz": {},
        "gz.msgs10": {},
        "gz.msgs10.entity_pb2": {"Entity": SimpleNamespace(LINK=3)},
        "gz.msgs10.entity_wrench_pb2": {"EntityWrench": message},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)


def test_plugin_gets_the_force_itself_and_gazebo_the_change() -> None:
    held, persistent = FakeNode(), FakeNode()
    for force in (HeldBodyForce(held), PersistentBodyForce(persistent)):
        force.set([2, 0, 0], [0, 0, 1])
        force.set([5, 0, 0], [0, 0, 1])
        force.set([5, 0, 0], [0, 0, 1])  # unchanged: nothing is sent
        force.clear()
        assert force.messages == 3
    assert held.sent == [(2, 1), (5, 1), (0, 0)]
    assert persistent.sent == [(2, 1), (3, 0), (-5, -1)]


def test_python_and_the_world_choose_the_same_plugin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ROBOTLAB_PLUGIN_DIR", str(tmp_path))
    config = load_drone_config("configs/environment/aerodynamics.json")

    def world_plugins() -> set[str | None]:
        world = build_world({"obstacles": []}, tmp_path / "w.sdf", config=config)
        return {p.get("name") for p in ET.parse(world).iterfind("./world/plugin")}

    node = FakeNode()
    body_force(node)
    assert node.topic == PERSISTENT_WRENCH_TOPIC
    assert "robotlab-build-plugins" in capsys.readouterr().out
    assert "gz::sim::systems::ApplyLinkWrench" in world_plugins()

    (tmp_path / plugins.BODY_WRENCH_LIBRARY).write_bytes(b"")
    body_force(node)
    assert node.topic == HELD_WRENCH_TOPIC
    assert capsys.readouterr().out == ""
    names = world_plugins()
    assert plugins.BODY_WRENCH_NAME in names
    assert "gz::sim::systems::ApplyLinkWrench" not in names
