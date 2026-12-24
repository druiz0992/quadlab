"""Small XML construction helpers for generated SDF models."""

from collections.abc import Iterable, Mapping
from pathlib import Path
import xml.etree.ElementTree as ET

from ...sensors.imaging.lidar_returns import RETRO_PER_REFLECTIVITY


def element(
    parent: ET.Element, tag: str, text: object = None, **attrs: str
) -> ET.Element:
    """Add ``<tag attrs>text</tag>`` to ``parent`` and return it."""
    child = ET.SubElement(parent, tag, attrs)
    if text is not None:
        child.text = str(text)
    return child


def fill(parent: ET.Element, values: Mapping[str, object]) -> None:
    """One child element per entry: ``{"mass": 2}`` gives ``<mass>2</mass>``."""
    for tag, value in values.items():
        element(parent, tag, value)


def joined(values: Iterable[object]) -> str:
    """``[1, 2, 3]`` as ``"1 2 3"``, the way SDF writes vectors."""
    return " ".join(map(str, values))


def pose_text(values: Iterable[float]) -> str:
    """A pose x, y, z (m), roll, pitch, yaw (rad), with 6 digits per number."""
    return " ".join(f"{float(v):.6g}" for v in values)


def add_inertial(
    link: ET.Element,
    mass_kg: float,
    inertia_kg_m2: Iterable[float],
    centre_m: Iterable[float] | None = None,
) -> None:
    """Mass and principal inertias (xx, yy, zz) of a link. ``centre_m`` moves
    the centre of mass away from the link origin."""
    inertial = element(link, "inertial")
    if centre_m is not None:
        element(inertial, "pose", joined(centre_m) + " 0 0 0")
    element(inertial, "mass", mass_kg)
    fill(element(inertial, "inertia"), dict(zip(("ixx", "iyy", "izz"), inertia_kg_m2)))


def box_inertia(mass_kg: float, size_m: Iterable[float]) -> list[float]:
    """Principal inertias (kg m²) of a solid box: Ixx = m (y² + z²) / 12, ..."""
    x, y, z = size_m
    squares = (y * y + z * z, x * x + z * z, x * x + y * y)
    return [mass_kg * value / 12 for value in squares]


def cylinder(
    link: ET.Element, name: str, kind: str, radius: float, length: float, pose: str
) -> ET.Element:
    """Cylinder ``kind`` (``visual`` or ``collision``) along its own z axis."""
    shape = element(link, kind, name=name)
    element(shape, "pose", pose)
    geometry = element(element(shape, "geometry"), "cylinder")
    fill(geometry, dict(radius=radius, length=length))
    return shape


def add_color(visual: ET.Element, color: str) -> None:
    """Plain colour of a visual, ``"r g b a"`` from 0 to 1."""
    fill(element(visual, "material"), dict(ambient=color, diffuse=color))


def plugin(parent: ET.Element, library: str, system: str) -> ET.Element:
    """Add one of Gazebo's own systems, e.g. ``plugin(world, "imu", "Imu")``."""
    return element(
        parent,
        "plugin",
        filename=f"gz-sim-{library}-system",
        name=f"gz::sim::systems::{system}",
    )


def box(
    link: ET.Element,
    name: str,
    size: Iterable[float],
    color: str,
    pose: str = "0 0 0 0 0 0",
    collision: bool = True,
    reflectivity: float | None = None,
) -> None:
    """Box visual (and collision). ``reflectivity`` sets the lidar laser_retro."""
    for kind in (["visual", "collision"] if collision else ["visual"]):
        shape = element(
            link, kind, name=name if kind == "collision" else name + "_visual"
        )
        element(shape, "pose", pose)
        element(element(element(shape, "geometry"), "box"), "size", joined(size))
        if kind == "visual":
            add_color(shape, color)
            if reflectivity is not None:
                # Gazebo's gpu_lidar reports this as the beam intensity.
                element(shape, "laser_retro", RETRO_PER_REFLECTIVITY * reflectivity)


def textured_box(
    link: ET.Element,
    name: str,
    size: Iterable[float],
    mesh_path: Path,
    albedo_map: Path,
    pose: str = "0 0 0 0 0 0",
    collision: bool = True,
    reflectivity: float | None = None,
) -> None:
    """Box collision plus a mesh visual (``textures.write_box_obj``) carrying
    the albedo map (white diffuse, so the image colours show unchanged)."""
    if collision:
        shape = element(link, "collision", name=name)
        element(shape, "pose", pose)
        geometry = element(element(shape, "geometry"), "box")
        element(geometry, "size", joined(size))
    visual = element(link, "visual", name=name + "_visual")
    element(visual, "pose", pose)
    element(element(element(visual, "geometry"), "mesh"), "uri", mesh_path.as_uri())
    material = element(visual, "material")
    element(material, "ambient", "1 1 1 1")
    element(material, "diffuse", "1 1 1 1")
    metal = element(element(material, "pbr"), "metal")
    element(metal, "albedo_map", str(albedo_map))
    element(metal, "roughness", 0.9)
    element(metal, "metalness", 0.0)
    if reflectivity is not None:
        element(visual, "laser_retro", RETRO_PER_REFLECTIVITY * reflectivity)
