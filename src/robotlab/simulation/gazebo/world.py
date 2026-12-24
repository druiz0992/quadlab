"""Generate a portable Gazebo Harmonic world from editable JSON boxes."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from ...sensors.imaging.lidar_returns import RETRO_PER_REFLECTIVITY

import numpy as np
from numpy.typing import NDArray

from .sdf import (
    add_color,
    add_inertial,
    box,
    box_inertia,
    element,
    fill,
    joined,
    plugin,
    textured_box,
)
from .textures import (
    texture_image,
    validate_color,
    validate_texture,
    write_box_obj,
    write_png,
)
from ..moving_obstacles import validate_moving_obstacle
from ..terrain import Terrain, validate_terrain
from .plugins import (
    BODY_WRENCH_FILENAME,
    BODY_WRENCH_NAME,
    LOCKSTEP_FILENAME,
    LOCKSTEP_NAME,
    body_wrench_plugin_available,
    lockstep_barrier,
)
from .payload_model import add_payload
from .race_models import GATE_PREFIX, add_gates, add_race_opponents
from .vehicle import build_drone, spawn_position
from .wheeled_vehicle import (
    OPPONENT_COLORS,
    OPPONENT_ODOMETRY_TOPIC,
    build_wheeled_vehicle,
    opponent_name,
)
from ...core.measurements import GpsReading
from ...core.gates import GateCourse
from ...core.track import Track
from ..wheeled.config import WHEELED_KINDS
from ..wheeled.ground import (
    GroundModel,
    SurfaceZone,
    surfaces_from_scene,
    validate_surfaces,
)
from ..wheeled.spawn import (
    kinematic_spawn_pose,
    spawn_pose,
    spawn_xy_yaw,
    validate_spawn_points,
)
from .config import (
    WORLD_ELEVATION_M,
    DroneConfig,
    load_drone_config,
    wind_effects_enabled,
)

# Physics engine, written explicitly so a Gazebo upgrade cannot change it
# silently. These are gz-sim 8 / gz-physics 7's own defaults (verified: an
# unsupported detector logs "defaulting to [ode]"; lockstep outputs are
# byte-identical with and without them). See docs/2_simulation.md.
PHYSICS_ENGINE_PLUGIN = "gz-physics-dartsim-plugin"
DART_COLLISION_DETECTOR = "ode"
DART_SOLVER = "dantzig"


# Model names the generated world uses itself (vehicles, ground, terrain).
RESERVED_NAMES = frozenset({"drone", "ground", "terrain", *WHEELED_KINDS})


def load_scene(path: str | Path) -> dict[str, Any]:
    scene = json.loads(Path(path).read_text())
    names = set()
    for obstacle in scene["obstacles"]:
        name = obstacle["name"]
        if not name.isidentifier() or name in names or name in RESERVED_NAMES:
            raise ValueError(f"Invalid or duplicate obstacle name: {name}")
        names.add(name)
        for field in ["position", "size"]:
            values = np.asarray(obstacle[field], dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{name}: {field} must have three finite values")
        if min(obstacle["size"]) <= 0:
            raise ValueError(f"{name}: sizes must be positive")
        _check_reflectivity(obstacle.get("reflectivity"), name)
        _check_appearance(obstacle, name)
        moment = obstacle.get("magnetic_moment_am2")
        if moment is not None and (
            np.asarray(moment, dtype=float).shape != (3,)
            or not np.isfinite(np.asarray(moment, dtype=float)).all()
        ):
            raise ValueError(f"{name}: magnetic_moment_am2 needs three finite values")
    _check_reflectivity(scene.get("ground_reflectivity"), "ground_reflectivity")
    if "ground_texture" in scene:
        scene["ground_texture"] = validate_texture(
            scene["ground_texture"], "ground_texture"
        )
    size = scene.get("ground_size_m", 100.0)
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, float))
        or not 10 <= size <= 20000
    ):
        raise ValueError("ground_size_m must be between 10 and 20000 m")
    if "terrain" in scene:
        scene["terrain"] = validate_terrain(scene["terrain"])
    for entry in scene.get("moving_obstacles", []):
        validate_moving_obstacle(entry)
        name = entry["name"]
        if not name.isidentifier() or name in names or name in RESERVED_NAMES:
            raise ValueError(f"Invalid or duplicate obstacle name: {name}")
        names.add(name)
    # Wheeled-robot scene keys (ignored by multirotors): friction zones and
    # start positions; see simulation/wheeled/.
    validate_surfaces(scene)
    validate_spawn_points(scene.get("spawn_points", []))
    Track.from_scene(scene)
    GateCourse.from_scene(scene)
    if any(name.startswith(GATE_PREFIX) for name in names):
        raise ValueError(f"Names starting with {GATE_PREFIX} are for race gates")
    return scene


def _check_appearance(obstacle: dict[str, Any], name: str) -> None:
    """Optional ``texture``, ``color`` (RGB 0..1), and ``visual_only`` (a
    marking without collision, e.g. a floor patch); validated in place."""
    if "texture" in obstacle:
        obstacle["texture"] = validate_texture(obstacle["texture"], name)
    if "color" in obstacle:
        obstacle["color"] = validate_color(obstacle["color"], f"{name}: color")
    if not isinstance(obstacle.get("visual_only", False), bool):
        raise ValueError(f"{name}: visual_only must be true or false")


def _check_reflectivity(value: object, name: str) -> None:
    """Optional lidar reflectivity: positive; above 1 means retroreflective."""
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= 10
    ):
        raise ValueError(f"{name}: reflectivity must be in (0, 10]")


def add_moving_obstacle(
    world: ET.Element, entry: Mapping[str, Any], mass_kg: float = 1000.0
) -> ET.Element:
    """Heavy, gravity-free box driven by Gazebo's VelocityControl system.

    The mass makes the drone, not the obstacle, yield in collisions; Python
    publishes velocity commands on /model/<name>/cmd_vel.
    """
    model = element(world, "model", name=entry["name"])
    element(model, "pose", joined(entry["waypoints"][0]) + " 0 0 0")
    link = element(model, "link", name="link")
    element(link, "gravity", "false")
    add_inertial(link, mass_kg, box_inertia(mass_kg, entry["size"]))
    box(link, "box", entry["size"], ".75 .25 .2 1")
    plugin(model, "velocity-control", "VelocityControl")
    return model


def moving_obstacle_sdf(entry: Mapping[str, Any]) -> str:
    """Standalone SDF text for spawning a moving obstacle at run time."""
    root = ET.Element("sdf", version="1.9")
    add_moving_obstacle(root, entry)
    return ET.tostring(root, encoding="unicode")


def scene_terrain(scene: Mapping[str, Any]) -> Terrain | None:
    """Terrain object for a loaded scene, or None for flat ground."""
    return Terrain(scene["terrain"]) if "terrain" in scene else None


def add_terrain(
    world: ET.Element,
    terrain: Terrain,
    mesh_path: Path,
    reflectivity: float | None = None,
) -> None:
    """Static mesh model for the terrain; collision and visual share the mesh."""
    terrain.write_obj(mesh_path)
    model = element(world, "model", name="terrain")
    element(model, "static", "true")
    link = element(model, "link", name="link")
    for kind in ("collision", "visual"):
        shape = element(link, kind, name=f"terrain_{kind}")
        mesh = element(element(shape, "geometry"), "mesh")
        element(mesh, "uri", Path(mesh_path).resolve().as_uri())
        if kind == "visual":
            add_color(shape, ".42 .5 .35 1")
            if reflectivity is not None:
                element(shape, "laser_retro", RETRO_PER_REFLECTIVITY * reflectivity)


GROUND_COLOR = ".45 .5 .45 1"


OBSTACLE_COLOR = ".65 .45 .3 1"


def add_box(
    link: ET.Element,
    name: str,
    size: Sequence[float],
    color: str,
    texture: dict[str, Any] | None,
    texture_dir: Path,
    pose: str = "0 0 0 0 0 0",
    collision: bool = True,
    reflectivity: float | None = None,
) -> None:
    """A plain box, or with ``texture`` a textured one: the tile PNG and
    box mesh are written to ``texture_dir`` as ``<name>.png``/``.obj``."""
    if texture is None:
        box(link, name, size, color, pose, collision, reflectivity)
        return
    texture_dir.mkdir(parents=True, exist_ok=True)
    image = (texture_dir / f"{name}.png").resolve()
    mesh = (texture_dir / f"{name}.obj").resolve()
    write_png(image, texture_image(texture))
    write_box_obj(mesh, size, texture["tile_m"])
    textured_box(link, name, size, mesh, image, pose, collision, reflectivity)


def add_obstacle(
    world: ET.Element, obstacle: Mapping[str, Any], texture_dir: Path
) -> None:
    """Static box obstacle with its colour, texture, and collision setting."""
    name = obstacle["name"]
    model = element(world, "model", name=name)
    element(model, "static", "true")
    element(model, "pose", joined(obstacle["position"]) + " 0 0 0")
    color = obstacle.get("color")
    add_box(
        element(model, "link", name="link"),
        "box",
        obstacle["size"],
        OBSTACLE_COLOR if color is None else joined([*color, 1]),
        obstacle.get("texture"),
        texture_dir / name,
        collision=not obstacle.get("visual_only", False),
        reflectivity=obstacle.get("reflectivity"),
    )


def add_ground(world: ET.Element, scene: dict, texture_dir: Path) -> None:
    """Static ground: one 0.1 m box with its top at z = 0, or, when the
    terrain has ditches (cut below z = 0), a frame of four boxes around the
    terrain square so the terrain mesh is the only surface inside it.
    ``ground_texture`` textures the top (and each strip) of the ground."""
    size = scene.get("ground_size_m", 100.0)
    texture = scene.get("ground_texture")
    model = element(world, "model", name="ground")
    element(model, "static", "true")
    link = element(model, "link", name="link")
    terrain = scene.get("terrain")
    reflectivity = scene.get("ground_reflectivity")
    if not terrain or not terrain.get("ditches"):
        add_box(
            link,
            "ground_collision",
            [size, size, 0.1],
            GROUND_COLOR,
            texture,
            texture_dir / "ground",
            "0 0 -.05 0 0 0",
            reflectivity=reflectivity,
        )
        return
    half_x, half_y = (v / 2 for v in terrain["size_m"])
    outer = size / 2
    # Two full-width strips (north/south) and two between them (east/west).
    strips = (
        ("north", (0, (outer + half_y) / 2), (size, outer - half_y)),
        ("south", (0, -(outer + half_y) / 2), (size, outer - half_y)),
        ("east", ((outer + half_x) / 2, 0), (outer - half_x, 2 * half_y)),
        ("west", (-(outer + half_x) / 2, 0), (outer - half_x, 2 * half_y)),
    )
    for name, (x, y), (length_x, length_y) in strips:
        add_box(
            link,
            f"ground_{name}",
            [length_x, length_y, 0.1],
            GROUND_COLOR,
            texture,
            texture_dir / "ground",
            f"{x:.6g} {y:.6g} -.05 0 0 0",
            reflectivity=reflectivity,
        )


def world_elevation_m(path: str | Path) -> float:
    """Spherical-coordinates elevation of an SDF world in metres (0 if absent)."""
    text = ET.parse(path).findtext("./world/spherical_coordinates/elevation")
    return 0.0 if text is None else float(text)


SURFACE_COLORS = {
    "asphalt": ".22 .22 .24 1",
    "tarmac": ".22 .22 .24 1",
    "kerb": ".85 .2 .2 1",
    "gravel": ".72 .66 .52 1",
    "grass": ".35 .6 .3 1",
    "mud": ".4 .3 .2 1",
    "soil": ".5 .38 .25 1",
    "sand": ".86 .78 .55 1",
    "ice": ".85 .92 .98 1",
    "snow": ".95 .95 .97 1",
}
SURFACE_DEFAULT_COLOR = ".55 .55 .5 1"
# Surface visuals float this far above z = 0 (and above earlier zones).
SURFACE_LAYER_M = 0.002


def zone_mesh(zone: SurfaceZone) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Flat triangle mesh of a surface zone: vertices (n×2) and faces (m×3).

    Rectangles are two triangles; strips are a ribbon of quads whose edge
    points are offset along the mitred normal at every vertex (miter length
    capped at twice the half width for very sharp joints).
    """
    if zone.shape == "rectangle":
        c, s = np.cos(zone.yaw_rad), np.sin(zone.yaw_rad)
        hx, hy = zone.size_m[0] / 2, zone.size_m[1] / 2
        corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        rotated = corners @ np.array([[c, s], [-s, c]]) + np.asarray(zone.center_m)
        return rotated, np.array([[0, 1, 2], [0, 2, 3]])
    points = np.asarray(zone.points_m, float)
    closed = zone.closed
    count = len(points)
    previous = (
        np.roll(points, 1, axis=0) if closed else np.vstack([points[:1], points[:-1]])
    )
    following = (
        np.roll(points, -1, axis=0) if closed else np.vstack([points[1:], points[-1:]])
    )
    tangent_in = points - previous
    tangent_out = following - points
    if not closed:
        tangent_in[0] = tangent_out[0]
        tangent_out[-1] = tangent_in[-1]
    tangent_in /= np.maximum(np.linalg.norm(tangent_in, axis=1, keepdims=True), 1e-9)
    tangent_out /= np.maximum(np.linalg.norm(tangent_out, axis=1, keepdims=True), 1e-9)
    tangent = tangent_in + tangent_out
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    in_normal = np.column_stack([-tangent_in[:, 1], tangent_in[:, 0]])
    miter = 1 / np.maximum(np.sum(normal * in_normal, axis=1), 0.5)
    offset = (zone.width_m / 2) * miter[:, None] * normal
    vertices = np.vstack([points + offset, points - offset])
    faces = []
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        faces += [(i, j, count + j), (i, count + j, count + i)]
    return vertices, np.asarray(faces, np.int64)


def write_zone_obj(
    path: Path, vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> None:
    """Wavefront OBJ of a flat mesh with upward normals (DART-safe format)."""
    lines = [f"v {x:.3f} {y:.3f} 0" for x, y in vertices]
    lines.append("vn 0 0 1")
    lines += [f"f {a + 1}//1 {b + 1}//1 {c + 1}//1" for a, b, c in faces]
    Path(path).write_text("\n".join(lines) + "\n")


def add_surface_visuals(
    world: ET.Element, scene: Mapping[str, Any], mesh_dir: Path
) -> None:
    """Visual-only meshes for flat-ground surface zones (no collision), one
    per zone in ``mesh_dir`` (``surface_<k>.obj``), layered in zone order.

    Zones on terrain are not drawn (a flat patch would not follow the height
    field); their friction still applies.
    """
    if "terrain" in scene:
        return
    _, zones = surfaces_from_scene(scene)
    if not zones:
        return
    model = element(world, "model", name="surfaces")
    element(model, "static", "true")
    link = element(model, "link", name="link")
    for index, zone in enumerate(zones):
        color = SURFACE_COLORS.get(zone.surface.name, SURFACE_DEFAULT_COLOR)
        path = Path(mesh_dir) / f"surface_{index}.obj"
        write_zone_obj(path, *zone_mesh(zone))
        visual = element(link, "visual", name=f"zone_{index}")
        element(visual, "pose", f"0 0 {SURFACE_LAYER_M * (index + 1)} 0 0 0")
        mesh = element(element(visual, "geometry"), "mesh")
        element(mesh, "uri", path.resolve().as_uri())
        add_color(visual, color)


def _add_wheeled(
    world: ET.Element,
    scene: dict[str, Any],
    config: DroneConfig,
    terrain: Terrain | None,
    mesh_dir: Path,
) -> None:
    """The wheeled vehicle, its wrench system, and surface visuals."""
    vehicle = config.wheeled
    if vehicle is None:
        raise ValueError("no wheeled vehicle configured")
    plugin(world, "apply-link-wrench", "ApplyLinkWrench")
    add_surface_visuals(world, scene, mesh_dir)
    ground = GroundModel.from_scene(scene, terrain)
    x, y, yaw = spawn_xy_yaw(config.data, scene)
    pose = spawn_pose(vehicle, ground, x, y, yaw)
    build_wheeled_vehicle(world, vehicle, config.data, pose)
    names = {obstacle["name"] for obstacle in scene["obstacles"]}
    opponents = config.data["ground_vehicle"]["opponents"]
    kinematic = opponents["mode"] == "kinematic"
    for index in range(1, opponents["count"] + 1):
        name = opponent_name(vehicle, index)
        if name in names:
            raise ValueError(f"scene obstacle name {name!r} is used by an opponent")
        x, y, yaw = spawn_xy_yaw(config.data, scene, offset=index)
        place = kinematic_spawn_pose if kinematic else spawn_pose
        build_wheeled_vehicle(
            world,
            vehicle,
            config.data,
            place(vehicle, ground, x, y, yaw),
            name=name,
            sensors=False,
            odometry_topic=OPPONENT_ODOMETRY_TOPIC.format(name=name),
            color=OPPONENT_COLORS[(index - 1) % len(OPPONENT_COLORS)],
            kinematic_rate_hz=opponents["update_rate_hz"] if kinematic else None,
        )


def build_world(
    scene: dict[str, Any],
    output: Path,
    render_sensors: bool = False,
    control_mode: str = "velocity",
    config: DroneConfig | None = None,
) -> Path:
    """Write the world file for ``scene`` and the configured vehicle.

    Meshes and textures go next to ``output``, which is returned. The order
    of the parts matters: Gazebo runs its systems in this order.
    """
    config = config or load_drone_config(render_sensors=render_sensors)
    settings, output = config.data, Path(output)
    root = ET.Element("sdf", version="1.9")
    world = element(root, "world", name="robotlab")
    _add_physics(world, config)
    _add_systems(world, config)
    _add_location(world)
    _add_sun(world)
    _add_scenery(world, scene, output.parent)
    terrain = scene_terrain(scene)
    if terrain is not None:
        mesh = output.parent / "terrain.obj"
        add_terrain(world, terrain, mesh, scene.get("ground_reflectivity"))
    if config.wheeled is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        _add_wheeled(world, scene, config, terrain, output.parent)
    else:
        _add_race(world, scene, settings["race"])
        build_drone(world, render_sensors, control_mode, config, terrain=terrain)
    if settings["payload"]["enabled"]:
        add_payload(world, settings["payload"], spawn_position(settings, terrain))
    ET.indent(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="unicode", xml_declaration=True)
    return output


def _add_race(
    world: ET.Element, scene: Mapping[str, Any], race: Mapping[str, Any]
) -> None:
    """Gates and opponents of a drone race. Raises ValueError for opponents in
    a scene without gates, or with the name of an obstacle."""
    course = GateCourse.from_scene(scene)
    opponents = race["opponents"]
    if course is None:
        if opponents:
            raise ValueError("race.opponents needs a scene with race gates")
        return
    entries = [*scene["obstacles"], *scene.get("moving_obstacles", [])]
    used = {entry["name"] for entry in entries} & {o["name"] for o in opponents}
    if used:
        raise ValueError(f"Obstacles and opponents share a name: {sorted(used)}")
    add_gates(world, course)
    add_race_opponents(world, course, opponents, race["opponent_rate_hz"])


def _add_physics(world: ET.Element, config: DroneConfig) -> None:
    """Gravity, time step, speed limit, and solver."""
    simulation = config.data["simulation"]
    # Project convention (and the EKF): 9.81 m/s². Gazebo's default is 9.8.
    element(world, "gravity", "0 0 -9.81")
    physics = element(world, "physics", name="fixed", type="dart")
    element(physics, "max_step_size", simulation["step_s"])
    # Wheeled robots: Gazebo runs bursts unthrottled and Python paces the
    # run to real_time_factor (its own processing would otherwise add to
    # Gazebo's paced time; experiments/wheeled/wheeled_mission.py).
    unthrottled = config.wheeled is not None
    factor = 0 if unthrottled else simulation["real_time_factor"]
    element(physics, "real_time_factor", factor)
    dart = element(physics, "dart")
    element(dart, "collision_detector", DART_COLLISION_DETECTOR)
    element(element(dart, "solver"), "solver_type", DART_SOLVER)


def _add_systems(world: ET.Element, config: DroneConfig) -> None:
    """Gazebo's systems: physics, sensors, wind, and external forces."""
    settings = config.data
    if lockstep_barrier(settings) == "plugin":
        # First system: its PreUpdate holds each step until Python grants it.
        element(world, "plugin", filename=LOCKSTEP_FILENAME, name=LOCKSTEP_NAME)
    engine = element(plugin(world, "physics", "Physics"), "engine")
    element(engine, "filename", PHYSICS_ENGINE_PLUGIN)
    for library, system in (
        ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"),
        ("contact", "Contact"),
        ("imu", "Imu"),
        ("navsat", "NavSat"),
        ("air-pressure", "AirPressure"),
    ):
        plugin(world, library, system)
    if config.render_sensors:
        element(plugin(world, "sensors", "Sensors"), "render_engine", "ogre2")
    if wind_effects_enabled(settings["wind"]):
        _add_wind(world, settings["wind"])
    drag = settings["aerodynamics"]["body_drag"]["enabled"]
    if drag or settings["fixed_wing"]["enabled"]:
        # Python computes these forces; Gazebo holds the newest (body_drag.py).
        if body_wrench_plugin_available():
            element(
                world, "plugin", filename=BODY_WRENCH_FILENAME, name=BODY_WRENCH_NAME
            )
        else:
            plugin(world, "apply-link-wrench", "ApplyLinkWrench")
    # Gazebo computes the magnetic field from spherical_coordinates (an
    # internal declination/inclination/strength table), ignoring any world
    # <magnetic_field>. Its defaults publish gauss in a north-east-down frame;
    # request tesla in the world's ENU frame instead.
    magnetometer = plugin(world, "magnetometer", "Magnetometer")
    fill(magnetometer, dict(use_earth_frame_ned="false", use_units_gauss="false"))


def _add_wind(world: ET.Element, wind: dict[str, Any]) -> None:
    """Mean wind (m/s, world axes) with regular gusts."""
    # Still-air drag alone uses zero wind velocity.
    velocity = wind["velocity_enu_mps"] if wind["enabled"] else [0.0, 0.0, 0.0]
    element(element(world, "wind"), "linear_velocity", joined(velocity))
    effects = plugin(world, "wind-effects", "WindEffects")
    element(effects, "force_approximation_scaling_factor", wind["force_scale_per_s"])
    horizontal = element(effects, "horizontal")
    magnitude = element(horizontal, "magnitude")
    element(magnitude, "time_for_rise", wind["rise_time_s"])
    fill(
        element(magnitude, "sin"),
        dict(
            amplitude_percent=wind["gust_amplitude_fraction"],
            period=wind["gust_period_s"],
        ),
    )
    element(element(horizontal, "direction"), "time_for_rise", wind["rise_time_s"])
    element(element(effects, "vertical"), "time_for_rise", wind["rise_time_s"])


def _add_location(world: ET.Element) -> None:
    """Where the world's origin is on Earth (for GPS and the compass)."""
    fill(
        element(world, "spherical_coordinates"),
        dict(
            surface_model="EARTH_WGS84",
            world_frame_orientation="ENU",
            latitude_deg=40.4168,
            longitude_deg=-3.7038,
            elevation=WORLD_ELEVATION_M,
            heading_deg=0,
        ),
    )


def _add_sun(world: ET.Element) -> None:
    light = element(world, "light", name="sun", type="directional")
    fill(light, dict(pose="0 0 20 0 0 0", diffuse=".9 .9 .9 1", direction="-.3 -.4 -1"))


def _add_scenery(world: ET.Element, scene: dict[str, Any], folder: Path) -> None:
    """Ground, obstacles, and moving obstacles; textures go to ``folder``."""
    texture_dir = folder / "textures"
    add_ground(world, scene, texture_dir)
    for obstacle in scene["obstacles"]:
        add_obstacle(world, obstacle, texture_dir)
    for entry in scene.get("moving_obstacles", []):
        add_moving_obstacle(world, entry)


def reference_from_world(world: str | Path) -> GpsReading:
    """WGS84 origin of a generated world's local ENU frame (its
    ``spherical_coordinates``); raises ValueError for anything but a WGS84,
    ENU world with zero heading."""
    coordinates = ET.parse(world).find("./world/spherical_coordinates")
    if (
        coordinates is None
        or coordinates.findtext("surface_model") != "EARTH_WGS84"
        or coordinates.findtext("world_frame_orientation") != "ENU"
        or float(coordinates.findtext("heading_deg", "0")) != 0
    ):
        raise ValueError("Estimators require a WGS84, ENU world with zero heading")

    def number(tag: str) -> float:
        text = coordinates.findtext(tag)
        if text is None:
            raise ValueError(f"World spherical_coordinates lacks {tag}")
        return float(text)

    return GpsReading(
        number("latitude_deg"), number("longitude_deg"), number("elevation")
    )
