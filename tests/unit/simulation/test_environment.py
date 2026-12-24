import socket

import pytest

from robotlab.simulation.gazebo import environment
from robotlab.simulation.gazebo.environment import (
    gazebo_environment,
    isolate_transport,
)


def test_snap_environment_cleanup_preserves_ros():
    original = {
        "LD_LIBRARY_PATH": "/opt/ros/jazzy/lib:/snap/core20/current/lib",
        "GTK_PATH": "/snap/code/271/usr/lib/gtk",
        "GIO_MODULE_DIR": "/home/david/snap/code/common/.cache/gio-modules",
        "DISPLAY": ":0",
        "GZ_PARTITION": "test",
    }
    clean = gazebo_environment(original)
    assert clean["LD_LIBRARY_PATH"] == "/opt/ros/jazzy/lib"
    assert "GTK_PATH" not in clean
    assert "GIO_MODULE_DIR" not in clean
    assert clean["DISPLAY"] == ":0"
    assert clean["GZ_PARTITION"] == "test"
    assert "GTK_PATH" in original


def test_each_run_gets_its_own_partition_and_ports():
    env: dict[str, str] = {}
    isolate_transport("test", env)
    assert env["GZ_PARTITION"].startswith("test_")
    assert env["GZ_IP"] == "127.0.0.1"
    messages, services = (int(env[name]) for name in environment.DISCOVERY_VARIABLES)
    assert messages in environment.DISCOVERY_PORTS and services == messages + 1


def test_second_run_in_a_process_keeps_the_ports():
    """The Gazebo library reads the ports only once per process."""
    env: dict[str, str] = {}
    isolate_transport(environ=env)
    first = dict(env)
    isolate_transport(environ=env)
    assert env["GZ_PARTITION"] != first["GZ_PARTITION"]
    for name in environment.DISCOVERY_VARIABLES:
        assert env[name] == first[name]


def test_ports_set_by_the_user_are_kept():
    env = {"GZ_DISCOVERY_MSG_PORT": "10317", "GZ_IP": "10.0.0.2"}
    isolate_transport(environ=env)
    assert env["GZ_DISCOVERY_MSG_PORT"] == "10317" and env["GZ_IP"] == "10.0.0.2"
    assert "GZ_DISCOVERY_SRV_PORT" not in env


def test_ports_in_use_are_skipped(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as busy:
        busy.bind(("", 0))
        port = busy.getsockname()[1]
        monkeypatch.setattr(environment, "DISCOVERY_PORTS", [port])
        with pytest.raises(RuntimeError, match="No free UDP ports"):
            isolate_transport(environ={})
