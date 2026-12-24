"""Environment variables of a Gazebo run: private connection, library paths."""

from collections.abc import Mapping
from collections.abc import MutableMapping
import os
import random
import socket
import uuid

# Below 32768, where Linux starts handing out ports to other programs.
DISCOVERY_PORTS = range(20000, 32000, 2)
DISCOVERY_VARIABLES = ("GZ_DISCOVERY_MSG_PORT", "GZ_DISCOVERY_SRV_PORT")


def isolate_transport(
    label: str = "robotlab", environ: MutableMapping[str, str] | None = None
) -> None:
    """Keep this run's Gazebo messages separate from every other run's.

    Call it before the first Gazebo ``Node`` is created. Gazebo inherits the
    variables. Two things are set:

    - a new partition name, so runs do not receive each other's messages;
    - two discovery ports. Programs use these to find each other's topics.
      On the default ports every run hears every other run. With 16 runs at
      once, announcements were lost, and about 1 run in 4 missed a sensor
      or a command topic for the whole flight.

    The ports are chosen once per process, because the Gazebo library reads
    them only once. Values already set by the user are kept.
    """
    env = os.environ if environ is None else environ
    env["GZ_PARTITION"] = f"{label}_{uuid.uuid4().hex}"
    env.setdefault("GZ_IP", "127.0.0.1")
    if not any(name in env for name in DISCOVERY_VARIABLES):
        first = _free_port_pair()
        for offset, name in enumerate(DISCOVERY_VARIABLES):
            env[name] = str(first + offset)


def _free_port_pair() -> int:
    """A random port p such that UDP ports p and p + 1 are unused.

    Raises RuntimeError if 100 random pairs are all in use.
    """
    # Not the experiment's seeded generator: this must differ between runs.
    for _ in range(100):
        port = random.SystemRandom().choice(DISCOVERY_PORTS)
        if _udp_port_free(port) and _udp_port_free(port + 1):
            return port
    raise RuntimeError("No free UDP ports for Gazebo discovery")


def _udp_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind(("", port))
        except OSError:
            return False
    return True


def gazebo_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Keep Snap IDE libraries out of the system Gazebo process."""
    env = dict(os.environ if environ is None else environ)
    for key in [
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GIO_MODULE_DIR",
        "QT_PLUGIN_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
    ]:
        if key in env:
            separator = " " if key == "LD_PRELOAD" else ":"
            paths = [p for p in env[key].split(separator) if p and "/snap/" not in p]
            if paths:
                env[key] = separator.join(paths)
            else:
                env.pop(key)
    # RobotLab's own system plugins (lockstep barrier).
    from .plugins import plugin_dir

    search = [p for p in env.get("GZ_SIM_SYSTEM_PLUGIN_PATH", "").split(":") if p]
    env["GZ_SIM_SYSTEM_PLUGIN_PATH"] = ":".join(search + [str(plugin_dir())])
    return env
