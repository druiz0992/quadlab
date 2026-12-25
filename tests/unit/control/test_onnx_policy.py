"""ONNX policy controller with fake sessions (no onnxruntime needed)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from robotlab.control.legged import LeggedControlState, TrunkState, WalkCommand
from robotlab.control.onnx_policy import (
    MOUTH_CLOSED_RAD,
    OBSERVATION_NAMES,
    OnnxPolicyController,
    observation_width,
    projected_gravity,
)
from robotlab.core.algorithms import AlgorithmContext, SensorDescription
from robotlab.core.legged import LeggedProperties
from robotlab.core.measurements import ImuReading, Sample, JointStateReading
from robotlab.sensors.bus import STREAMS
from robotlab.testing.plugins import (
    check_legged_controller,
    legged_context,
    nominal_legged,
)

ROBOT = nominal_legged()
N = ROBOT.joint_count
WIDTH = observation_width(N)
# The test biped with a mouth servo after the left leg, like the 2026-12
# Microduck (layout.py: the mouth sits between the two legs' blocks).
MOUTH_NAMES = ROBOT.joint_names[:3] + ("mouth",) + ROBOT.joint_names[3:]
MOUTHED = LeggedProperties(
    name="mouthed_test_biped",
    joint_names=MOUTH_NAMES,
    target_lower_rad=np.full(7, -1.5),
    target_upper_rad=np.full(7, 1.5),
    position_gain=np.full(7, 6.0),
    initial_target_rad=np.array([0, 0, 0, 0.01, 0, 0, 0]),
    mass_kg=0.64,
    control_rate_hz=50.0,
)
MOUTH_LAYOUT = ",".join(OBSERVATION_NAMES + ("mouth_command",))


@dataclass
class Tensor:
    name: str
    shape: list[Any]


class FakeSession:
    """Feed-forward (or LSTM) session returning ``action`` and recording feeds."""

    def __init__(
        self,
        metadata: dict[str, str] | None = None,
        action: Any = 0.1,
        lstm: tuple[int, int] | None = None,
        width: int = WIDTH,
        actions: int = N,
    ) -> None:
        self.metadata = metadata or {}
        self.action = action
        self.lstm = lstm
        self.width = width
        self.actions = actions
        self.feeds: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[Tensor]:
        inputs = [Tensor("obs", [1, self.width])]
        if self.lstm:
            layers, hidden = self.lstm
            inputs += [
                Tensor("h_in", [layers, 1, hidden]),
                Tensor("c_in", [layers, 1, hidden]),
            ]
        return inputs

    def get_outputs(self) -> list[Tensor]:
        names = ["actions", "h_out", "c_out"] if self.lstm else ["actions"]
        return [Tensor(name, []) for name in names]

    def get_modelmeta(self) -> Any:
        return type("Meta", (), {"custom_metadata_map": self.metadata})()

    def run(self, _: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append({k: v.copy() for k, v in feeds.items()})
        action = np.full((1, self.actions), self.action, dtype=np.float32)
        if not self.lstm:
            return [action]
        return [action, feeds["h_in"] + 1, feeds["c_in"] + 2]


def controller(
    session: FakeSession, context: AlgorithmContext | None = None, **options: Any
) -> OnnxPolicyController:
    return OnnxPolicyController(
        context or legged_context(ROBOT), options, session=session
    )


def state(
    t_ns: int = 20_000_000,
    *,
    trunk_pitch_rad: float | None = 0.0,
    imu: bool = True,
    robot: LeggedProperties = ROBOT,
) -> LeggedControlState:
    """Joint angles 0, 0.1, 0.2, ... rad in robot order, all at 0.5 rad/s."""
    count = robot.joint_count
    joints = Sample(
        "sensors/joint_encoders",
        1,
        0,
        t_ns,
        0,
        STREAMS["joint_encoders"][1],
        JointStateReading(
            t_ns,
            robot.joint_names,
            (0,) * count,
            np.arange(count, dtype=np.float64) * 0.1,
            np.full(count, 0.5),
        ),
    )
    reading = Sample(
        "sensors/imu",
        1,
        0,
        t_ns,
        0,
        STREAMS["imu"][1],
        ImuReading(np.array([0.0, 0.0, 9.81]), np.array([0.1, 0.2, 0.3])),
    )
    trunk = None
    if trunk_pitch_rad is not None:
        half = trunk_pitch_rad / 2
        trunk = TrunkState(
            np.zeros(3),
            np.zeros(3),
            np.array([0, np.sin(half), 0, np.cos(half)]),
            np.zeros(3),
        )
    return LeggedControlState(t_ns, joints, reading if imu else None, trunk)


def test_projected_gravity_of_a_forward_lean() -> None:
    np.testing.assert_allclose(projected_gravity(np.array([0, 0, 0, 1.0])), [0, 0, -1])
    half = 0.3 / 2
    g = projected_gravity(np.array([0, np.sin(half), 0, np.cos(half)]))
    np.testing.assert_allclose(g, [np.sin(0.3), 0, -np.cos(0.3)], atol=1e-12)


def test_observation_layout_and_targets() -> None:
    session = FakeSession({"action_scale": "0.5"})
    policy = controller(session, twist=[0.2, 0.0, 0.0])
    obs = policy.observation(state(), None)
    assert obs.dtype == np.float32 and obs.shape == (WIDTH,)
    np.testing.assert_allclose(obs[0:3], [0.1, 0.2, 0.3], atol=1e-7)  # gyro
    np.testing.assert_allclose(obs[3:6], [0, 0, -1])  # gravity from trunk truth
    np.testing.assert_allclose(
        obs[6 : 6 + N], np.arange(N) * 0.1, atol=1e-6
    )  # minus 0 default
    np.testing.assert_allclose(obs[6 + N : 6 + 2 * N], 0.5)
    np.testing.assert_allclose(obs[6 + 2 * N : 6 + 3 * N], 0.0)  # no previous action
    np.testing.assert_allclose(obs[6 + 3 * N :], [0.2] + [0.0] * 12, atol=1e-7)
    targets = policy.update(state(), None, 0.0)
    assert targets.position_rad == pytest.approx((0.05,) * N)
    second = policy.observation(state(), None)
    np.testing.assert_allclose(
        second[6 + 2 * N : 6 + 3 * N], 0.1, atol=1e-7
    )  # last action


def test_request_overrides_twist_and_twist_waits() -> None:
    policy = controller(FakeSession(), twist=[0.3, 0.0, 0.0], twist_after_s=1.0)
    assert policy.observation(state(500_000_000), None)[6 + 3 * N] == 0.0
    assert policy.observation(state(1_000_000_000), None)[6 + 3 * N] == pytest.approx(
        0.3
    )
    command = policy.observation(state(), WalkCommand(-0.1, 0.05, 0.7))[
        6 + 3 * N : 6 + 3 * N + 3
    ]
    np.testing.assert_allclose(command, [-0.1, 0.05, 0.7], atol=1e-7)


def test_estimated_attitude_replaces_the_accelerometer() -> None:
    policy = controller(FakeSession())
    base = state(trunk_pitch_rad=None)
    half = 0.2 / 2  # estimated pitch 0.2 rad
    estimated = LeggedControlState(
        base.sim_time_ns,
        base.joints,
        base.imu,
        attitude_xyzw=np.array([0, np.sin(half), 0, np.cos(half)]),
    )
    assert estimated.source == "estimate"
    obs = policy.observation(estimated, None)
    np.testing.assert_allclose(obs[3:6], [np.sin(0.2), 0, -np.cos(0.2)], atol=1e-6)


def test_imu_mount_and_sensor_only_gravity() -> None:
    # IMU yawed 90 deg: sensor x is body y.
    s = np.sqrt(0.5)
    sensors = {
        "imu": SensorDescription("imu", "biped/imu", 250.0, (0, 0, 0), (0, 0, s, s)),
        "joint_encoders": SensorDescription("joint_encoders", "biped/joints", 50.0),
    }
    context = AlgorithmContext(
        legged_context(ROBOT).gps_reference,
        legged_context(ROBOT).vehicle,
        sensors,
        legged=ROBOT,
    )
    policy = controller(FakeSession(), context)
    obs = policy.observation(state(trunk_pitch_rad=None), None)
    np.testing.assert_allclose(obs[0:3], [-0.2, 0.1, 0.3], atol=1e-6)
    np.testing.assert_allclose(obs[3:6], [0, 0, -1], atol=1e-7)  # -f/|f|
    first = controller(FakeSession()).observation(
        state(trunk_pitch_rad=None, imu=False), None
    )
    np.testing.assert_allclose(first[0:6], [0, 0, 0, 0, 0, -1])


def test_metadata_default_pose_and_checks() -> None:
    names = ",".join(ROBOT.joint_names)
    meta = {"joint_names": names, "default_joint_pos": ",".join(["0.1"] * N)}
    policy = controller(FakeSession(meta))
    assert policy.update(state(), None, 0.0).position_rad == pytest.approx((0.2,) * N)
    with pytest.raises(ValueError, match="observation layout"):
        controller(FakeSession({"observation_names": "base_ang_vel,joint_pos"}))
    with pytest.raises(ValueError, match="width 37 [(]38 with a mouth command[)]"):
        controller(FakeSession(width=61))
    with pytest.raises(ValueError, match="action_scale"):
        controller(FakeSession(), action_scale=0.0)
    with pytest.raises(ValueError, match="unknown options"):
        controller(FakeSession(), gain=1)
    with pytest.raises(ValueError, match="twist"):
        controller(FakeSession(), twist=[0.1])


def test_policy_joints_are_matched_by_name() -> None:
    # The policy lists the joints in reverse: k is robot joint 5 - k.
    default = [0.01 * k for k in range(N)]
    meta = {
        "joint_names": ",".join(reversed(ROBOT.joint_names)),
        "default_joint_pos": ",".join(str(v) for v in default),
    }
    policy = controller(FakeSession(meta))
    obs = policy.observation(state(), None)
    expected = [0.1 * (N - 1 - k) - 0.01 * k for k in range(N)]
    np.testing.assert_allclose(obs[6 : 6 + N], expected, atol=1e-6)
    targets = policy.update(state(), None, 0.0).position_rad
    assert targets == pytest.approx(tuple(0.01 * (N - 1 - j) + 0.1 for j in range(N)))


def test_mouthless_policy_holds_the_mouth() -> None:
    meta = {"joint_names": ",".join(ROBOT.joint_names)}
    session = FakeSession(meta)  # 6 joints: width 37, 6 actions
    policy = controller(session, legged_context(MOUTHED))
    no_joints = LeggedControlState(0, None, None)
    assert policy.update(no_joints, None, 0.0).position_rad == pytest.approx(
        (0, 0, 0, 0.01, 0, 0, 0)
    )
    obs = policy.observation(state(robot=MOUTHED), None)
    np.testing.assert_allclose(obs[6 : 6 + N], [0, 0.1, 0.2, 0.4, 0.5, 0.6], atol=1e-6)
    targets = policy.update(state(robot=MOUTHED), None, 0.0).position_rad
    assert targets == pytest.approx((0.1, 0.1, 0.1, 0.01, 0.1, 0.1, 0.1))
    summary = policy.summary()
    assert summary["held_joints"] == ["mouth"] and summary["mouth_owner"] is None
    assert summary["observation_width"] == 37
    held = controller(
        FakeSession(meta), legged_context(MOUTHED), held_targets_rad={"mouth": -0.05}
    )
    assert held.update(state(robot=MOUTHED), None, 0.0).position_rad[3] == -0.05


def mouth_session(**metadata: str) -> FakeSession:
    """A 7-joint mouth-v1 policy (width 41) for MOUTHED, scale 0.5."""
    meta = {
        "joint_names": ",".join(MOUTH_NAMES),
        "observation_names": MOUTH_LAYOUT,
        "layout": "mouth-v1",
        "action_scale": "0.5",
        **metadata,
    }
    return FakeSession(meta, width=observation_width(7, True), actions=7)


def test_mouth_command_and_robot_owned_mouth() -> None:
    policy = controller(mouth_session(), legged_context(MOUTHED), mouth_command_rad=0.2)
    obs = policy.observation(state(robot=MOUTHED), None)
    assert obs.shape == (41,) and obs[-1] == pytest.approx(0.2)
    targets = policy.update(state(robot=MOUTHED), None, 0.0).position_rad
    # Legs: default 0 + 0.5 * 0.1; the mouth goes to the command, not the action.
    assert targets == pytest.approx((0.05, 0.05, 0.05, 0.2, 0.05, 0.05, 0.05))
    last = policy.observation(state(robot=MOUTHED), None)[6 + 14 : 6 + 21]
    np.testing.assert_allclose(last, [0.1, 0.1, 0.1, 0.38, 0.1, 0.1, 0.1], atol=1e-6)
    summary = policy.summary()
    assert summary["mouth_owner"] == "robot" and summary["mouth_command_rad"] == 0.2
    closed = controller(mouth_session(), legged_context(MOUTHED))
    assert closed.observation(state(robot=MOUTHED), None)[-1] == pytest.approx(
        MOUTH_CLOSED_RAD
    )


def test_policy_owned_mouth_and_the_override() -> None:
    context = legged_context(MOUTHED)
    policy = controller(mouth_session(mouth="policy"), context)
    assert policy.update(state(robot=MOUTHED), None, 0.0).position_rad[3] == (
        pytest.approx(0.01 + 0.05)
    )
    robot = controller(mouth_session(mouth="policy"), context, mouth_owner="robot")
    assert robot.update(state(robot=MOUTHED), None, 0.0).position_rad[3] == (
        pytest.approx(MOUTH_CLOSED_RAD)
    )
    # Without metadata the layout is judged by the width: 41 = 40 + mouth.
    bare = controller(FakeSession(width=41, actions=7), context)
    assert bare.mouth_command and bare.mouth_owner == "robot"


def test_mouth_and_joint_checks() -> None:
    context = legged_context(MOUTHED)
    with pytest.raises(ValueError, match="not joints of the robot"):
        controller(FakeSession({"joint_names": "left_knee,tail"}))
    with pytest.raises(ValueError, match="twice"):
        controller(FakeSession({"joint_names": "left_knee,left_knee"}))
    with pytest.raises(ValueError, match="needs a mouth joint"):
        controller(FakeSession({"observation_names": MOUTH_LAYOUT}, width=38))
    with pytest.raises(ValueError, match="not supported"):
        controller(mouth_session(layout="mouth-v2"), context)
    with pytest.raises(ValueError, match="not supported"):
        names = ",".join(OBSERVATION_NAMES)
        controller(FakeSession({"layout": "mouth-v1", "observation_names": names}))
    with pytest.raises(ValueError, match="not one of"):
        controller(mouth_session(mouth="beak"), context)
    with pytest.raises(ValueError, match="'policy' needs a mouth joint"):
        controller(FakeSession(), mouth_owner="policy")
    with pytest.raises(ValueError, match="mouth_command_rad must be in"):
        controller(mouth_session(), context, mouth_command_rad=1.0)
    with pytest.raises(ValueError, match="not a joint the policy leaves"):
        controller(FakeSession(), held_targets_rad={"left_knee": 0.1})
    meta = {"joint_names": ",".join(ROBOT.joint_names)}
    with pytest.raises(ValueError, match="must be a number"):
        controller(FakeSession(meta), context, held_targets_rad={"mouth": "open"})


def test_lstm_state_is_carried_between_periods() -> None:
    session = FakeSession(lstm=(1, 4))
    policy = controller(session)
    policy.update(state(), None, 0.0)
    policy.update(state(), None, 0.02)
    np.testing.assert_array_equal(session.feeds[0]["h_in"], np.zeros((1, 1, 4)))
    np.testing.assert_array_equal(session.feeds[1]["h_in"], np.ones((1, 1, 4)))
    np.testing.assert_array_equal(session.feeds[1]["c_in"], np.full((1, 1, 4), 2.0))
    assert policy.summary()["recurrent"] is True


def test_non_finite_action_and_missing_inputs_raise() -> None:
    with pytest.raises(RuntimeError, match="non-finite"):
        controller(FakeSession(action=np.nan)).update(state(), None, 0.0)
    no_joints = LeggedControlState(0, None, None)
    with pytest.raises(RuntimeError, match="no joint encoder"):
        controller(FakeSession()).observation(no_joints, None)
    holding = controller(FakeSession())
    assert holding.update(no_joints, None, 0.0).position_rad == (0.0,) * N
    assert holding.summary()["periods_without_joints"] == 1
    with pytest.raises(ValueError, match="policy_path"):
        OnnxPolicyController(legged_context(ROBOT), {})
    with pytest.raises(ValueError, match="not found"):
        OnnxPolicyController(legged_context(ROBOT), {"policy_path": "/no/policy.onnx"})


def test_contract_kit_accepts_the_policy_controller() -> None:
    def factory(context: AlgorithmContext, options: Any) -> OnnxPolicyController:
        return OnnxPolicyController(context, options, session=FakeSession())

    report = check_legged_controller(factory)
    # First probes: no samples yet (default pose held), then 0.1 rad actions.
    assert report.commands[0].position_rad == (0.0,) * N
    assert report.commands[-1].position_rad == pytest.approx((0.1,) * N)
    assert report.summary["periods_without_joints"] == 2
