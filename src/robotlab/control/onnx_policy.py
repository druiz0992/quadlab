"""Legged controller running an exported RL policy (ONNX), e.g. the Microduck's.

Follows Pollen Robotics' Microduck policy contract (microduck
``docs/policy-manifest.md`` and ``docs/recurrent-policies.md``, and
microduck_rl ``src/mjlab_microduck/layout.py``): every control period
(50 Hz for the Microduck) the policy maps one observation to one action per
*policy joint*, and the joint target is ``default + scale · action``.

Policy joints are the model's ``joint_names`` metadata (every robot joint
when it has none), matched to the robot's joints by name, in the policy's
order. Robot joints the policy does not drive are *held*: at their start
keyframe target, or at option ``held_targets_rad`` (joint name -> rad). So a
14-joint Microduck policy (before 2026-12) runs on the 15-joint model whose
mouth is a servo, as Pollen's runtime does.

The observation is, in order (body axes, SI units; n = policy joints):

1. ``base_ang_vel`` (3): gyro rate, from the newest IMU sample rotated by
   the IMU mount into trunk axes;
2. ``projected_gravity`` (3): the unit gravity direction in trunk axes,
   Rᵀ (0, 0, −1). With trunk truth (control state source ``truth``) R is
   the true attitude, standing in for the robot's onboard IMU fusion; with
   ``estimate`` R is the IMU attitude filter's estimate; with ``sensors``
   it is −f/|f| of the newest specific force f, which is exact only when
   the trunk is not accelerating;
3. ``joint_pos`` (n): encoder angles minus the default pose;
4. ``joint_vel`` (n): encoder velocities;
5. ``actions`` (n): the previous raw action (zeros at first);
6. ``command`` (13): twist (forward m/s, left m/s, yaw rate rad/s) from the
   ``WalkCommand`` request, else option ``twist`` once ``twist_after_s`` has
   passed; then head pose (4) and body pose (6), held at zero;
7. ``mouth_command`` (1), only in the ``mouth-v1`` layout (Microduck
   policies since 2026-12, 65 numbers for 15 joints): the wanted mouth
   angle, option ``mouth_command_rad`` (rad from the mouth's zero, from
   ``MOUTH_CLOSED_RAD`` to ``MOUTH_OPEN_RAD``; closed by default, as the
   robot idles).

The layout is the metadata's ``observation_names`` (and ``layout``, when
present, must be ``mouth-v1``); a model without them is judged by its
input width. Who moves the mouth follows the metadata ``mouth`` (option
``mouth_owner`` overrides it): ``robot`` (the default) holds the mouth
joint at ``mouth_command_rad`` and feeds that back as its last action,
discarding the policy's mouth action, as the robot's software does;
``policy`` lets the action drive it, and is refused for a policy without a
``mouth`` joint.

Before the first IMU sample (the first period) the gyro reads zero and
gravity points straight down. Before the first joint encoder sample the
policy is not run: the default pose is held, counted in ``summary()``
(``periods_without_joints``). Every policy joint must be a robot joint,
named once; ``default_joint_pos`` (one per policy joint) and
``action_scale`` come from the metadata unless the options override them.
Feed-forward models take ``obs`` [1, W]; LSTM
exports also take ``h_in``/``c_in`` [layers, 1, hidden] and return
``h_out``/``c_out``, which are kept from period to period (zero at start).
A non-finite action raises RuntimeError. ``onnxruntime`` (the ``policies``
extra) is imported only when a policy file is loaded.
"""

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core.algorithms import AlgorithmContext
from ..core.legged import JointTargets, LeggedProperties
from .legged import LeggedControlState, WalkCommand

OBSERVATION_NAMES = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
    "head_command",
    "body_command",
)
MOUTH_OBSERVATION = "mouth_command"
MOUTH_LAYOUT = "mouth-v1"  # metadata ``layout`` of the 65-wide Microduck policies
COMMAND_WIDTH = 13  # twist 3, head pose 4, body pose 6
MOUTH_JOINT = "mouth"
MOUTH_OWNERS = ("robot", "policy")
# Mouth travel (rad from the joint's zero) as Pollen's robot software drives
# it (microduck_rl layout.py): closed -5 deg, fully open +30 deg.
MOUTH_CLOSED_RAD = -0.0872664626
MOUTH_OPEN_RAD = 0.5235987756
DEFAULTS: dict[str, Any] = dict(
    policy_path="",
    action_scale=None,  # None: the model's metadata, else 1.0
    twist=[0.0, 0.0, 0.0],
    twist_after_s=0.0,
    held_targets_rad={},  # held joint name -> target; others: start keyframe
    mouth_command_rad=MOUTH_CLOSED_RAD,
    mouth_owner=None,  # None: the model's metadata ``mouth``, else "robot"
)


def observation_width(joint_count: int, mouth_command: bool = False) -> int:
    """Observation length for ``joint_count`` policy joints: 61 for 14, and
    65 for 15 with a mouth command."""
    return 6 + 3 * joint_count + COMMAND_WIDTH + int(mouth_command)


def projected_gravity(quaternion_xyzw: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rᵀ (0, 0, −1) for the body-to-world quaternion (x, y, z, w)."""
    x, y, z, w = quaternion_xyzw / np.linalg.norm(quaternion_xyzw)
    # Minus the third row of R (world z expressed in body axes).
    return -np.array(
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    )


class OnnxPolicyController:
    """``LeggedController`` running an ONNX policy (see module docs).

    ``session`` replaces ``onnxruntime.InferenceSession(policy_path)`` (tests
    pass a fake); it needs ``get_inputs``, ``get_outputs``, ``run``, and
    ``get_modelmeta``.
    """

    def __init__(
        self,
        context: AlgorithmContext,
        options: Mapping[str, Any],
        session: Any | None = None,
    ) -> None:
        if context.legged is None:
            raise ValueError("OnnxPolicyController needs a legged robot")
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"OnnxPolicyController: unknown options {sorted(unknown)}")
        self.options = {**DEFAULTS, **options}
        self._check_sensors(context)
        self.robot = context.legged
        self._imu_to_body = context.sensors["imu"].to_body()[0]
        self._sha256: str | None = None
        if session is None:
            session, self._sha256 = _load_session(str(self.options["policy_path"]))
        self.session = session
        metadata = dict(session.get_modelmeta().custom_metadata_map)
        self.joint_names, self.joint_index = _policy_joints(metadata, self.robot)
        self.mouth_command = _has_mouth_command(
            metadata, _obs_width(session), len(self.joint_names)
        )
        if self.mouth_command and MOUTH_JOINT not in self.joint_names:
            raise ValueError(
                f"a {MOUTH_OBSERVATION} policy needs a {MOUTH_JOINT} joint"
            )
        self.width = observation_width(len(self.joint_names), self.mouth_command)
        self.default = self._default_pose(metadata)
        self.scale = self._action_scale(metadata)
        self.twist = _twist(self.options)
        self.mouth_command_rad = _mouth_command_rad(self.options)
        self.mouth_owner = self._mouth_owner(metadata)
        self.hold = self._hold_targets()
        self._inputs = self._check_io(session)
        self._state = {
            name: np.zeros(shape, dtype=np.float32)
            for name, shape in self._inputs.items()
            if name != "obs"
        }
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float32)
        self._gravity = np.array([0.0, 0.0, -1.0])
        self.inferences = 0
        self.periods_without_joints = 0

    @staticmethod
    def _check_sensors(context: AlgorithmContext) -> None:
        missing = {"imu", "joint_encoders"} - set(context.sensors)
        if missing:
            raise ValueError(
                f"OnnxPolicyController needs sensors {sorted(missing)} enabled"
            )

    def _default_pose(self, metadata: Mapping[str, str]) -> NDArray[np.float64]:
        """Default pose of the policy joints from the metadata, else their
        start keyframe targets."""
        if "default_joint_pos" not in metadata:
            return np.array(self.robot.initial_target_rad[self.joint_index])
        default = np.array([float(v) for v in metadata["default_joint_pos"].split(",")])
        if default.shape != (len(self.joint_names),):
            raise ValueError("policy default_joint_pos has the wrong joint count")
        return default

    def _mouth_owner(self, metadata: Mapping[str, str]) -> str | None:
        """Who moves the mouth (module docs); None when the policy has no
        mouth joint. Raises ValueError for an unknown owner, or ``policy``
        without a mouth joint."""
        owner = self.options["mouth_owner"] or metadata.get("mouth") or "robot"
        if owner not in MOUTH_OWNERS:
            raise ValueError(
                f"mouth owner {owner!r} is not one of {', '.join(MOUTH_OWNERS)}"
            )
        if MOUTH_JOINT in self.joint_names:
            return str(owner)
        if owner == "policy":
            raise ValueError(f"mouth owner 'policy' needs a {MOUTH_JOINT} joint")
        return None

    def _hold_targets(self) -> NDArray[np.float64]:
        """One target per robot joint: held joints at their keyframe target
        or ``held_targets_rad``; policy joints at their default pose."""
        overrides = self.options["held_targets_rad"]
        if not isinstance(overrides, Mapping):
            raise ValueError("held_targets_rad must map joint names to radians")
        hold = np.array(self.robot.initial_target_rad)
        for name, value in overrides.items():
            if name not in self.robot.joint_names or name in self.joint_names:
                raise ValueError(
                    f"held_targets_rad: {name!r} is not a joint the policy leaves "
                    "to hold"
                )
            hold[self.robot.index(name)] = _finite(value, f"held_targets_rad.{name}")
        hold[self.joint_index] = self.default
        return hold

    def _action_scale(self, metadata: Mapping[str, str]) -> float:
        value = self.options["action_scale"]
        if value is None:
            value = float(metadata.get("action_scale", 1.0))
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError("action_scale must be a positive number")
        return float(value)

    def _check_io(self, session: Any) -> dict[str, tuple[int, ...]]:
        """Input name -> shape; raises ValueError for an unsupported signature."""
        inputs = {i.name: i.shape for i in session.get_inputs()}
        outputs = [o.name for o in session.get_outputs()]
        width = self.width
        if set(inputs) == {"obs"}:
            if len(outputs) != 1:
                raise ValueError("a feed-forward policy needs exactly one output")
            return {"obs": (1, width)}
        if set(inputs) != {"obs", "h_in", "c_in"} or not {
            "actions",
            "h_out",
            "c_out",
        } <= set(outputs):
            raise ValueError(
                "unsupported policy signature: inputs obs (+ h_in, c_in for LSTM), "
                "outputs actions (+ h_out, c_out)"
            )
        shapes: dict[str, tuple[int, ...]] = {"obs": (1, width)}
        for name in ("h_in", "c_in"):
            shape = tuple(inputs[name])
            if len(shape) != 3 or not all(isinstance(d, int) and d > 0 for d in shape):
                raise ValueError(
                    f"LSTM state {name} needs a static [layers, 1, hidden] shape"
                )
            shapes[name] = shape
        if shapes["h_in"] != shapes["c_in"]:
            raise ValueError("LSTM h_in and c_in shapes differ")
        return shapes

    def observation(
        self, state: LeggedControlState, request: WalkCommand | None
    ) -> NDArray[np.float32]:
        """The policy input for ``state`` (module docs), float32."""
        if state.joints is None:
            raise RuntimeError("OnnxPolicyController: no joint encoder sample yet")
        gyro = np.zeros(3)
        if state.imu is not None:
            gyro = self._imu_to_body @ np.asarray(
                state.imu.payload.best_angular_rate_rad_s
            )
        if state.trunk is not None:
            self._gravity = projected_gravity(state.trunk.quaternion_xyzw)
        elif state.attitude_xyzw is not None:
            self._gravity = projected_gravity(state.attitude_xyzw)
        elif state.imu is not None:
            force = self._imu_to_body @ np.asarray(
                state.imu.payload.best_specific_force_mps2
            )
            if np.linalg.norm(force) > 0.1:  # keep the last direction in free fall
                self._gravity = -force / np.linalg.norm(force)
        command = np.zeros(COMMAND_WIDTH + int(self.mouth_command))
        command[:3] = self._twist(state.sim_time_ns, request)
        if self.mouth_command:
            command[-1] = self.mouth_command_rad
        joints = state.joints.payload
        return np.concatenate(
            [
                gyro,
                self._gravity,
                np.asarray(joints.position_rad)[self.joint_index] - self.default,
                np.asarray(joints.velocity_rad_s)[self.joint_index],
                self.last_action,
                command,
            ]
        ).astype(np.float32)

    def _twist(
        self, sim_time_ns: int, request: WalkCommand | None
    ) -> NDArray[np.float64]:
        if request is not None:
            return np.array(
                [request.forward_mps, request.left_mps, request.yaw_rate_rad_s]
            )
        if sim_time_ns * 1e-9 >= self.options["twist_after_s"]:
            return self.twist
        return np.zeros(3)

    def update(
        self, state: LeggedControlState, request: WalkCommand | None, dt_s: float
    ) -> JointTargets:
        if state.joints is None:
            self.periods_without_joints += 1
            return JointTargets(tuple(self.hold))
        feeds = {"obs": self.observation(state, request)[None, :], **self._state}
        names = [o.name for o in self.session.get_outputs()]
        results = dict(zip(names, self.session.run(None, feeds)))
        action_name = "actions" if "actions" in results else names[0]
        action = np.asarray(results[action_name], dtype=np.float32).reshape(-1)
        count = len(self.joint_names)
        if action.shape != (count,) or not np.all(np.isfinite(action)):
            raise RuntimeError(
                f"policy returned {action.shape[0]} actions or non-finite values "
                f"(needs {count} finite)"
            )
        for name, output in (("h_in", "h_out"), ("c_in", "c_out")):
            if name in self._state:
                self._state[name] = np.asarray(results[output], dtype=np.float32)
        if self.mouth_owner == "robot":
            # The robot's software sets the mouth itself: the action that
            # reaches mouth_command_rad replaces the policy's, so the target
            # and the fed-back last action agree (microduck_rl infer_policy).
            mouth = self.joint_names.index(MOUTH_JOINT)
            action[mouth] = (self.mouth_command_rad - self.default[mouth]) / self.scale
        self.last_action = action
        self.inferences += 1
        targets = self.hold.copy()
        targets[self.joint_index] = self.default + self.scale * action.astype(float)
        return JointTargets(tuple(targets))

    def summary(self) -> dict[str, Any]:
        held = [n for n in self.robot.joint_names if n not in self.joint_names]
        return dict(
            policy_path=self.options["policy_path"],
            policy_sha256=self._sha256,
            recurrent="h_in" in self._state,
            action_scale=self.scale,
            default_pose_rad=self.default.tolist(),
            observation_width=self.width,
            held_joints=held,
            mouth_owner=self.mouth_owner,
            mouth_command_rad=self.mouth_command_rad if self.mouth_owner else None,
            inferences=self.inferences,
            periods_without_joints=self.periods_without_joints,
        )


def _twist(options: Mapping[str, Any]) -> NDArray[np.float64]:
    twist = np.asarray(options["twist"], dtype=float)
    if twist.shape != (3,) or not np.all(np.isfinite(twist)):
        raise ValueError("twist needs three finite numbers (forward, left, yaw rate)")
    after = float(options["twist_after_s"])
    if not math.isfinite(after) or after < 0:
        raise ValueError("twist_after_s must be a nonnegative number")
    return twist


def _finite(value: Any, name: str) -> float:
    """``value`` as a float; raises ValueError unless it is a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _mouth_command_rad(options: Mapping[str, Any]) -> float:
    value = _finite(options["mouth_command_rad"], "mouth_command_rad")
    if not MOUTH_CLOSED_RAD - 1e-9 <= value <= MOUTH_OPEN_RAD + 1e-9:
        raise ValueError(
            f"mouth_command_rad must be in [{MOUTH_CLOSED_RAD:.4f}, "
            f"{MOUTH_OPEN_RAD:.4f}] (closed to open)"
        )
    return value


def _policy_joints(
    metadata: Mapping[str, str], robot: LeggedProperties
) -> tuple[tuple[str, ...], NDArray[np.int64]]:
    """Policy joint names (metadata ``joint_names``, else every robot joint)
    and each one's robot joint index; raises ValueError for a name the
    robot lacks or one given twice."""
    listed = metadata.get("joint_names")
    names = tuple(listed.split(",")) if listed is not None else robot.joint_names
    if len(set(names)) != len(names):
        raise ValueError(f"policy joints {listed} name a joint twice")
    missing = [name for name in names if name not in robot.joint_names]
    if missing:
        raise ValueError(
            f"policy joints {', '.join(missing)} are not joints of the robot "
            f"({', '.join(robot.joint_names)})"
        )
    return names, np.array([robot.index(name) for name in names], dtype=np.int64)


def _obs_width(session: Any) -> int:
    """Last dimension of the model's ``obs`` input; raises ValueError."""
    for tensor in session.get_inputs():
        if tensor.name == "obs" and isinstance(list(tensor.shape)[-1], int):
            return int(list(tensor.shape)[-1])
    raise ValueError("policy needs an input 'obs' with a fixed width")


def _has_mouth_command(
    metadata: Mapping[str, str], width: int, joint_count: int
) -> bool:
    """Whether the observation ends with ``mouth_command`` (module docs);
    raises ValueError for an unknown layout or a width that fits neither."""
    layout = metadata.get("observation_names")
    if layout is None:
        mouth = width == observation_width(joint_count, True)
    else:
        names = tuple(layout.split(","))
        if names not in (OBSERVATION_NAMES, OBSERVATION_NAMES + (MOUTH_OBSERVATION,)):
            raise ValueError(
                f"policy observation layout {layout} is not "
                f"{','.join(OBSERVATION_NAMES)}[,{MOUTH_OBSERVATION}]"
            )
        mouth = names[-1] == MOUTH_OBSERVATION
    named = metadata.get("layout")
    if named is not None and (named != MOUTH_LAYOUT or not mouth):
        raise ValueError(
            f"policy layout {named!r} is not supported (only {MOUTH_LAYOUT!r}, "
            f"which ends with {MOUTH_OBSERVATION})"
        )
    expected = observation_width(joint_count, mouth)
    if width != expected:
        plain = observation_width(joint_count)
        raise ValueError(
            f"policy needs an input 'obs' of width {plain} ({plain + 1} with a "
            f"mouth command) for {joint_count} joints, not {width}"
        )
    return mouth


def _load_session(path: str) -> tuple[Any, str]:
    """``onnxruntime`` session for ``path`` and the file's SHA-256; raises
    ValueError when the file or the package is missing."""
    if not path:
        raise ValueError("OnnxPolicyController needs option policy_path (.onnx file)")
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(
            f"policy {file} not found (download one from "
            "https://huggingface.co/pollen-robotics/microduck-policies)"
        )
    try:
        import onnxruntime
    except ImportError as error:
        raise ValueError(
            f"{error}. Install the policies extra: pip install -e .[policies]"
        ) from error
    session = onnxruntime.InferenceSession(
        str(file), providers=["CPUExecutionProvider"]
    )
    return session, hashlib.sha256(file.read_bytes()).hexdigest()
