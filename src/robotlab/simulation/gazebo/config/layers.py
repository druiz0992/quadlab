"""Read settings files and merge them.

Files are applied in order, and each one is called a layer. For example,
with these two files::

    a.json: {"wind": {"enabled": true, "rise_time_s": 2.0}}
    b.json: {"wind": {"rise_time_s": 5.0}}

loading a.json then b.json gives wind enabled with a rise time of 5 s.
Objects merge key by key, as above. Numbers, strings, and lists are
replaced as a whole.

A file can name other files under ``extends``. Those are applied first.
"""

from collections.abc import Sequence
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from ...wheeled.config import MUJOCO_KINDS, ROBOT_KINDS
from .defaults import DEFAULTS, FREE_FORM_KEYS
from .primitives import Settings

ConfigPaths = str | Path | Sequence[str | Path] | None
# A file's name and the settings it contains.
Layer = tuple[str, Settings]


def read_layers(paths: ConfigPaths) -> list[Layer]:
    """Read the files, and the files they extend, in the order they apply.

    Accepts no file, one path, or several. Raises ValueError if a file
    cannot be read, is not a JSON object, or extends itself.
    """
    if not paths:
        return []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    return [layer for path in paths for layer in _expand_layers(Path(path))]


def merge(defaults: Settings, supplied: Any, path: str = "config") -> Settings:
    """Return a copy of ``defaults`` with the ``supplied`` settings applied.

    ``path`` is the section's name in messages. Raises ValueError for a key
    that ``defaults`` does not have. Values are not checked here.
    """
    if not isinstance(supplied, dict):
        raise ValueError(f"{path} must be an object")
    unknown = supplied.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown {path} keys: {', '.join(sorted(unknown))}")
    result = deepcopy(defaults)
    for key, value in supplied.items():
        if key in FREE_FORM_KEYS:
            if not isinstance(value, dict):
                raise ValueError(f"{path}.{key} must be an object")
            result[key] = deepcopy(value)
        elif isinstance(defaults[key], dict):
            result[key] = merge(defaults[key], value, f"{path}.{key}")
        else:
            result[key] = value
    return result


def merge_layers(layers: Sequence[Layer]) -> tuple[Settings, dict[str, str]]:
    """Merge the layers over ``DEFAULTS``.

    Also returns which file last set each setting, for example
    ``{"wind.rise_time_s": "b.json"}``. Settings left at their default are
    not in it.
    """
    # Copy: callers may modify the returned settings.
    data = deepcopy(DEFAULTS)
    provenance: dict[str, str] = {}
    for source, layer in layers:
        data = merge(data, layer, f"{source}: config")
        _record_provenance(layer, source, provenance, DEFAULTS)
    return data, provenance


def robot_kind(
    robot: str | None,
    layers: Sequence[Layer],
    allowed: tuple[str, ...] = ROBOT_KINDS,
) -> str:
    """Robot kind from ``--robot`` and from ``robot.kind`` in the files.

    The last file that sets it wins; without any, it is ``robot`` or else
    ``multirotor``. Raises ValueError if ``--robot`` and the files disagree,
    or if the kind is not in ``allowed``.
    """
    kinds = [
        (source, layer["robot"]["kind"])
        for source, layer in layers
        if isinstance(layer.get("robot"), dict) and "kind" in layer["robot"]
    ]
    kind = kinds[-1][1] if kinds else (robot or "multirotor")
    if kind in MUJOCO_KINDS and allowed == ROBOT_KINDS:
        raise ValueError(
            f"robot.kind {kind!r} runs in MuJoCo: use robotlab --robot {kind} "
            "(settings: simulation/mujoco/config.py), not a Gazebo/batch config"
        )
    if kind not in allowed:
        raise ValueError(f"robot.kind must be one of {', '.join(allowed)}")
    if robot is not None and kind != robot:
        raise ValueError(
            f"--robot {robot} conflicts with robot.kind {kind!r} in {kinds[-1][0]}"
        )
    return str(kind)


def requested_robot_kind(robot: str | None, paths: ConfigPaths = None) -> str:
    """Robot kind of a run, including the kinds that run in MuJoCo.

    The command line uses it to choose the simulator before it loads the
    settings, so nothing else is checked. Raises ValueError as
    ``robot_kind`` does.
    """
    return robot_kind(robot, read_layers(paths), ROBOT_KINDS + MUJOCO_KINDS)


def _read_file(path: Path) -> Settings:
    """Read one JSON object from a file."""
    try:
        layer = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load drone config: {error}") from error
    if not isinstance(layer, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    return layer


def _expand_layers(path: Path, chain: tuple[Path, ...] = ()) -> list[Layer]:
    """Layers of one file: the files it extends, then the file itself.

    Paths in ``extends`` are relative to the file that contains them.
    ``chain`` holds the files being read, to detect a file that extends
    itself.
    """
    resolved = path.resolve()
    if resolved in chain:
        cycle = " -> ".join(str(p) for p in (*chain, resolved))
        raise ValueError(f"Config extends cycle: {cycle}")
    layer = _read_file(path)
    parents = layer.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not all(isinstance(p, str) for p in parents):
        raise ValueError(f"{path}: extends must be a path or a list of paths")
    layers = []
    for parent in parents:
        layers += _expand_layers(resolved.parent / parent, (*chain, resolved))
    layers.append((str(path), layer))
    return layers


def _record_provenance(
    layer: Settings,
    source: str,
    provenance: dict[str, str],
    defaults: Settings,
    prefix: str = "",
) -> None:
    """Note in ``provenance`` that ``source`` set each setting of ``layer``.

    ``defaults`` tells sections, which are entered, from plain settings.
    """
    for key, value in layer.items():
        default = defaults.get(key)
        if isinstance(value, dict) and isinstance(default, dict):
            _record_provenance(value, source, provenance, default, f"{prefix}{key}.")
        else:
            provenance[f"{prefix}{key}"] = source
