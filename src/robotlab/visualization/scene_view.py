"""The world in Rerun: the vehicle, its sensors, and the obstacles.

Shapes are read from the world file (SDF) once, at the start. Obstacles that
move, appear, or disappear during the run are updated afterwards.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from .obj_mesh import read_obj, textured_faces
from .rerun_stream import RerunStream

# Generated helper models that are not obstacles (drawn by other views).
SKIPPED_MODELS = frozenset({"surfaces"})
OBSTACLE_COLOR = [170, 115, 75]
TERRAIN_COLOR = [105, 125, 90]
# Marker colour, and whether the sensor points somewhere (along its +x axis).
SENSOR_STYLE = {
    "imu": ([255, 200, 0], False),
    "gps": ([0, 200, 255], False),
    "baro": ([150, 150, 255], False),
    "magnetometer": ([255, 80, 80], False),
    "rangefinder": ([0, 220, 120], True),
    "optical_flow": ([220, 120, 255], True),
    "camera": ([255, 255, 255], True),
    "lidar": ([255, 140, 0], False),
}


def _numbers(text: str | None) -> list[float]:
    """``"1 2 3"`` as numbers; a missing pose is all zeros."""
    return [float(v) for v in (text or "0 0 0 0 0 0").split()]


class SceneView:
    """Draws the world file ``world`` and keeps moving obstacles up to date.

    ``vehicle`` is the vehicle's model name in Gazebo; it is drawn at
    ``world/<vehicle>``. Poses are x, y, z (m), roll, pitch, yaw (rad).
    """

    def __init__(self, stream: RerunStream, world: Path | str, vehicle: str) -> None:
        self._stream, self._vehicle = stream, vehicle
        self._sdf = ET.parse(world)
        self._model_path = f'./world/model[@name="{vehicle}"]'
        self.obstacle_names: set[str] = set()
        self._obstacle_poses: dict[str, tuple[float, ...]] = {}
        self.lidar_pose = [0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        # Where a tethered payload's cable starts, in the drone's frame (m).
        anchor = self._sdf.findtext(f'{self._model_path}/link[@name="tether"]/pose')
        self.tether_anchor = None if anchor is None else _numbers(anchor)[:3]

    def draw(
        self,
        *,
        body_size_m: ArrayLike,
        body_color: list[int],
        target_m: ArrayLike | None,
        optical_flow_mount: Mapping[str, Any] | None,
    ) -> None:
        """Draw everything once: axes, target, vehicle, sensors, obstacles."""
        rr = self._stream.rr
        self._stream.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        if target_m is not None:
            target = rr.Points3D([target_m], radii=0.12, colors=[255, 160, 0])
            self._stream.log("world/target", target, static=True)
        self._draw_vehicle(np.asarray(body_size_m, float), body_color)
        self._draw_sensors(optical_flow_mount)
        for model in self._sdf.findall("./world/model"):
            name = model.get("name", "")
            if name not in {self._vehicle, "ground", *SKIPPED_MODELS}:
                self._draw_obstacle(name, model)

    # Vehicle and sensors ----------------------------------------------------

    def _draw_vehicle(self, size_m: np.ndarray, color: list[int]) -> None:
        rr = self._stream.rr
        self._stream.log(
            f"world/{self._vehicle}/body",
            rr.Boxes3D(half_sizes=[size_m / 2], colors=color),
            static=True,
        )
        # The arrows are children of the vehicle, so they turn with it and
        # show where +x (forward) points even while it pitches or rolls.
        for entity, arrow_color in ((self._vehicle, color), ("ekf", [230, 80, 180])):
            arrow = rr.Arrows3D(
                origins=[[0, 0, size_m[2] / 2 + 0.08]],
                vectors=[[max(size_m[:2]) * 1.8, 0, 0]],
                radii=0.025,
                colors=arrow_color,
            )
            self._stream.log(f"world/{entity}/heading", arrow, static=True)

    def _draw_sensors(self, optical_flow_mount: Mapping[str, Any] | None) -> None:
        sensors = f'{self._model_path}/link[@name="base_link"]/sensor'
        for sensor in self._sdf.findall(sensors):
            name = sensor.get("name", "")
            if name not in SENSOR_STYLE:
                continue
            pose = _numbers(sensor.findtext("pose"))
            if name == "lidar":
                self.lidar_pose = pose
            self._draw_sensor(name, pose)
        if optical_flow_mount is not None:
            # Computed in Python, so it is not in the world file.
            rotation = np.radians(optical_flow_mount["rotation_deg"])
            pose = [*optical_flow_mount["position_m"], *rotation]
            self._draw_sensor("optical_flow", pose)

    def _draw_sensor(self, name: str, pose: list[float]) -> None:
        """Marker at a sensor mount; an arrow shows the sensor +x axis."""
        rr = self._stream.rr
        color, directional = SENSOR_STYLE[name]
        path = f"world/{self._vehicle}/sensors/{name}"
        self._stream.log(path, self._transform(pose), static=True)
        marker = rr.Points3D([[0, 0, 0]], radii=0.02, colors=[color])
        self._stream.log(f"{path}/marker", marker, static=True)
        if directional:
            axis = rr.Arrows3D(
                origins=[[0, 0, 0]], vectors=[[0.15, 0, 0]], colors=[color]
            )
            self._stream.log(f"{path}/axis", axis, static=True)

    def _transform(self, pose: list[float]) -> Any:
        return self._stream.rr.Transform3D(
            translation=pose[:3],
            quaternion=Rotation.from_euler("xyz", pose[3:]).as_quat(),
        )

    # Obstacles --------------------------------------------------------------

    def _draw_obstacle(self, name: str, model: ET.Element) -> None:
        path = f"world/obstacles/{name}"
        self.obstacle_names.add(name)
        self._stream.log(path, self._transform(_numbers(model.findtext("pose"))))
        for index, visual in enumerate(model.findall("./link/visual")):
            mesh_uri = visual.findtext("./geometry/mesh/uri")
            size = visual.findtext("./geometry/box/size")
            if mesh_uri and mesh_uri.endswith(".obj"):
                self.draw_mesh(f"{path}/mesh{index}", mesh_uri)
            elif size:
                box = self._stream.rr.Boxes3D(
                    half_sizes=[np.array(_numbers(size)) / 2],
                    centers=[_numbers(visual.findtext("pose"))[:3]],
                    colors=[_color(visual)],
                )
                self._stream.log(f"{path}/box{index}", box, static=True)

    def draw_mesh(self, path: str, uri: str) -> None:
        """Show a generated OBJ mesh from its file:// URI: textured box
        meshes face by face with their tiled texture, others (terrain) in
        a plain colour (``visualization/obj_mesh.py``)."""
        rr = self._stream.rr
        mesh = read_obj(Path(unquote(urlparse(uri).path)))
        if (
            mesh.texture is None
            or not mesh.texture.is_file()
            or not len(mesh.texcoords)
        ):
            terrain = rr.Mesh3D(
                vertex_positions=mesh.positions,
                triangle_indices=mesh.corners[:, :, 0],
                vertex_colors=[TERRAIN_COLOR] * len(mesh.positions),
            )
            self._stream.log(path, terrain, static=True)
            return
        for index, face in enumerate(textured_faces(mesh, _read_tile(mesh.texture))):
            textured = rr.Mesh3D(
                vertex_positions=face.positions,
                triangle_indices=face.triangles,
                vertex_texcoords=face.texcoords,
                albedo_texture=face.image,
            )
            self._stream.log(f"{path}/face{index}", textured, static=True)

    def add_obstacle(self, name: str, size_m: ArrayLike) -> None:
        """Show an obstacle spawned at run time; its poses then update it."""
        self.obstacle_names.add(name)
        box = self._stream.rr.Boxes3D(
            half_sizes=[np.asarray(size_m) / 2], colors=[190, 60, 50]
        )
        self._stream.log(f"world/obstacles/{name}/box0", box, static=True)

    def remove_obstacle(self, name: str) -> None:
        """Hide an obstacle that was removed from the world."""
        self.obstacle_names.discard(name)
        self._obstacle_poses.pop(name, None)
        clear = self._stream.rr.Clear(recursive=True)
        self._stream.log(f"world/obstacles/{name}", clear)

    def move_opponent(
        self, name: str, position_m: ArrayLike, quaternion_xyzw: ArrayLike
    ) -> None:
        """Move an opponent by its own position messages. The slower general
        messages then no longer move it."""
        self.obstacle_names.discard(name)
        transform = self._stream.rr.Transform3D(
            translation=position_m, quaternion=quaternion_xyzw
        )
        self._stream.log(f"world/obstacles/{name}", transform)

    def move_obstacle(self, pose: Any) -> None:
        """Apply a Gazebo pose message, only if the obstacle really moved."""
        p, q = pose.position, pose.orientation
        key = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if self._obstacle_poses.get(pose.name) == key:
            return
        self._obstacle_poses[pose.name] = key
        transform = self._stream.rr.Transform3D(
            translation=key[:3], quaternion=list(key[3:])
        )
        self._stream.log(f"world/obstacles/{pose.name}", transform)


def _color(visual: ET.Element) -> list[int]:
    """The colour of a box in the world file, or brown."""
    text = visual.findtext("material/diffuse")
    if text is None:
        return OBSTACLE_COLOR
    return [round(255 * float(value)) for value in text.split()[:3]]


def _read_tile(texture: Path) -> np.ndarray:
    """A texture image as 8-bit RGB."""
    from matplotlib.image import imread

    tile = imread(texture)[..., :3]
    if tile.dtype != np.uint8:  # PNGs read as floats in [0, 1]
        tile = np.rint(tile * 255).astype(np.uint8)
    return tile
