"""Build the parts of a wheeled-robot mission before Gazebo starts.

``build_wheeled_parts`` is the entry point. It builds, in this order:

1. the sensor pipeline;
2. ``Algorithms``: your estimator and controller, and their log;
3. ``VehicleModels``: the robot, its trailer and plough, and opponents;
4. metrics, the health verdict, and the connections to Gazebo.

To add a part: write a small ``_build_...`` function, add its result to the
group it belongs to, and pass it on in ``build_wheeled_parts``.

An optional part is None when it is switched off in the settings.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...control.wheeled_keyboard import DriverInput
from ...core.track import Track
from ...core.wheeled_vehicle import WheeledProperties
from ...evaluation.health import HealthThresholds, RunHealth
from ...evaluation.laps import LapTimer
from ...sensors.wheel_encoders import WheelEncoderModel
from ...simulation.gazebo.body_drag import BurstImpulseWrench
from ...simulation.gazebo.config import DroneConfig
from ...simulation.gazebo.ingress import (
    OPPONENT_KIND_PREFIX,
    LockstepOrderer,
    MessageIngress,
    gz_sim_command,
    subscriptions,
)
from ...simulation.gazebo.odometry import OdometryVelocityFix
from ...simulation.gazebo.plugins import lockstep_barrier
from ...simulation.gazebo.stepping import TrackedNode, steps_per_period
from ...simulation.gazebo.hitch_models import (
    IMPLEMENT_LIFT_TOPIC,
    TRAILER_JOINT_TOPIC,
)
from ...simulation.gazebo.wheeled_vehicle import OPPONENT_ODOMETRY_TOPIC
from ...simulation.gazebo.world import reference_from_world
from ...simulation.wheeled.ground import GroundModel
from ...simulation.wheeled.implement import ImplementModel
from ...simulation.wheeled.model import WheeledVehicleModel
from ..common.gazebo_helpers import scheduled_periods_ns, step_ns
from ..common.mission import MissionRunner
from ..common.mission_setup import build_pipeline, build_powertrain, recorder_headless
from ..common.run_setup import PreparedWorld
from ..common.sensor_pipeline import SensorPipeline, TruthSnapshot
from ..harness.algorithm_debug import AlgorithmDebugLog
from ..harness.algorithms import AlgorithmStack, build_algorithm_stack
from ..harness.replay_log import ReplayRecorder, build_replay_recorder
from ..harness.run_evaluation import RunEvaluation
from .controllers import build_wheeled_controller
from .opponent_parts import build_opponents, opponent_period_ns
from .trailer import Trailer
from .wheeled_mission import WheeledParts

GRAVITY_MPS2 = 9.81
# Message kind of the trailer's joint angles.
TRAILER_KIND = "trailer"


@dataclass(frozen=True)
class WheeledRun:
    """What every builder may need: options, settings, world, connections.

    ``nominal`` is the vehicle algorithms know. ``vehicle`` is the one that
    is simulated (it differs with randomization). ``window`` is the driving
    window, or None. ``truth`` is for sensor models only, never for
    estimators.
    """

    args: Any
    config: DroneConfig
    prepared: PreparedWorld
    nominal: WheeledProperties
    vehicle: WheeledProperties
    window: Any | None
    recorder: Any
    node: TrackedNode
    truth: TruthSnapshot

    @property
    def settings(self) -> dict[str, Any]:
        """The nominal settings (same structure as ``DEFAULTS``)."""
        return self.config.data


@dataclass(frozen=True)
class Algorithms:
    """The estimator and controller plug-ins, their debug log, and the
    recording for ``robotlab-replay`` (None when off)."""

    stack: AlgorithmStack
    controller: Any | None
    debug: AlgorithmDebugLog
    replay: ReplayRecorder | None


@dataclass(frozen=True)
class VehicleModels:
    """The robot, what it carries or tows, and the other vehicles.

    ``implement`` is the plough; ``lift_publisher`` raises and lowers it.
    """

    ground: GroundModel
    wrench: BurstImpulseWrench
    opponents: tuple[Any, ...]
    implement: ImplementModel | None
    lift_publisher: Any | None
    trailer: Trailer | None

    @property
    def opponent_kinds(self) -> frozenset[str]:
        """Message kinds of the opponents, one each."""
        return frozenset(OPPONENT_KIND_PREFIX + o.name for o in self.opponents)


def build_recorder(
    args: Any, vehicle: WheeledProperties, prepared: PreparedWorld
) -> Any:
    """The Rerun recorder; opens the viewer unless the run is headless.
    With ``--no-recording``, a stand-in that does nothing."""
    if not args.recording:
        from ...visualization.null_recorder import NullRecorder

        return NullRecorder()
    from ...visualization.wheeled_rerun import WheeledRerunRecorder

    return WheeledRerunRecorder(
        prepared.world,
        prepared.output,
        recorder_headless(args),
        vehicle,
        prepared.scene,
    )


def build_wheeled_parts(run: WheeledRun) -> WheeledParts:
    """Build every part of the mission and subscribe to Gazebo's topics.

    Prints calibration warnings.
    """
    settings, vehicle = run.settings, run.vehicle
    pipeline = _build_pipeline(run)
    algorithms = _build_algorithms(run, pipeline)
    track = algorithms.stack.context.track
    models = _build_vehicle_models(run, algorithms.stack)
    ingress = MessageIngress()
    parts = WheeledParts(
        # The run
        args=run.args,
        config=run.config,
        output=run.prepared.output,
        randomization_draws=run.prepared.randomization_draws,
        recorder=run.recorder,
        truth=run.truth,
        keyboard=run.window,
        driver_input=_build_driver_input(run),
        # Gazebo
        node=run.node,
        barrier=_barrier(settings),
        ingress=ingress,
        orderer=_build_orderer(settings, pipeline, ingress, models),
        command=_gazebo_command(run),
        odometry_fix=OdometryVelocityFix(),
        # The vehicle and its surroundings
        model=_build_wheel_model(vehicle, models),
        wrench=models.wrench,
        encoders=WheelEncoderModel(
            settings["sensors"]["wheel_encoders"], vehicle.wheel_count
        ),
        opponents=models.opponents,
        implement=models.implement,
        lift_publisher=models.lift_publisher,
        trailer=models.trailer,
        # Sensors, algorithms, and scoring
        pipeline=pipeline,
        stack=algorithms.stack,
        controller=algorithms.controller,
        debug=algorithms.debug,
        replay=algorithms.replay,
        health=_build_health(run, models),
        evaluation=_build_evaluation(run, pipeline),
        laps=LapTimer(track) if track else None,
    )
    ingress.subscribe(run.node, _topics(run, models))
    return parts


# Sensors and algorithms -----------------------------------------------------


def _build_pipeline(run: WheeledRun) -> SensorPipeline:
    """The shared sensor pipeline. Models that only drones use are switched
    off (checked in simulation/wheeled/config.py)."""
    pipeline = build_pipeline(
        run.config,
        run.prepared,
        recorder=run.recorder,
        powertrain=build_powertrain(run.config, run.prepared.terrain),
        truth=run.truth,
        current_wind=lambda: np.zeros(3),
    )
    for warning in pipeline.calibration_warnings:
        print(f"Warning: {warning}")
    return pipeline


def _build_algorithms(run: WheeledRun, pipeline: SensorPipeline) -> Algorithms:
    settings, prepared = run.settings, run.prepared
    debug = AlgorithmDebugLog(
        prepared.output / "algorithm-debug.jsonl",
        rerun=run.recorder.log_algorithm_debug,
    )
    stack = build_algorithm_stack(
        settings,
        run.config.properties,
        reference_from_world(prepared.world),
        pipeline.bus_kinds(),
        rotor_mode=False,
        log=debug,
        need_bus=settings["algorithms"]["record_bus"] != "off",
        wheeled=run.nominal,
        track=reference_track(settings, prepared.scene),
    )
    controller = build_wheeled_controller(settings, stack.context, run.args.keyboard)
    replay = build_replay_recorder(
        prepared.output, settings, stack.context, run.vehicle.mass_kg * GRAVITY_MPS2
    )
    return Algorithms(stack=stack, controller=controller, debug=debug, replay=replay)


def reference_track(settings: dict[str, Any], scene: dict[str, Any]) -> Track | None:
    """``ground_vehicle.route`` as a track when it has waypoints, else the
    scene's track (or None)."""
    route = settings["ground_vehicle"]["route"]
    if route["waypoints_m"]:
        return Track.from_route(route["waypoints_m"], route["width_m"])
    return Track.from_scene(scene)


def _build_driver_input(run: WheeledRun) -> DriverInput | None:
    """Turns pressed keys into smooth throttle and steering."""
    if run.window is None:
        return None
    keyboard = run.settings["ground_vehicle"]["keyboard"]
    return DriverInput(keyboard["throttle_rate_per_s"], keyboard["steer_rate_per_s"])


# Vehicle and surroundings ---------------------------------------------------


def _build_vehicle_models(run: WheeledRun, stack: AlgorithmStack) -> VehicleModels:
    settings, vehicle, node = run.settings, run.vehicle, run.node
    ground = GroundModel.from_scene(run.prepared.scene, run.prepared.terrain)
    steps = steps_per_period(
        1 / settings["control"]["odometry_rate_hz"], settings["simulation"]["step_s"]
    )
    wrench = BurstImpulseWrench(node, f"{vehicle.model_name}::base_link", steps)

    def wrench_for(link: str) -> BurstImpulseWrench:
        # A node can advertise a topic only once, so all vehicles share it.
        return BurstImpulseWrench(node, link, steps, wrench.publisher)

    opponents = build_opponents(
        settings, vehicle, stack.context, ground, node, wrench_for
    )
    implement, lift_publisher = _build_implement(settings, ground, node)
    section = settings["ground_vehicle"]["trailer"]
    trailer = None
    if section["enabled"]:
        trailer_wrench = wrench_for(f"{vehicle.model_name}::trailer")
        trailer = Trailer(section, vehicle, ground, trailer_wrench)
    return VehicleModels(
        ground=ground,
        wrench=wrench,
        opponents=tuple(opponents),
        implement=implement,
        lift_publisher=lift_publisher,
        trailer=trailer,
    )


def _build_implement(
    settings: dict[str, Any], ground: GroundModel, node: TrackedNode
) -> tuple[ImplementModel | None, Any | None]:
    """The plough model and its lift publisher, or (None, None)."""
    section = settings["ground_vehicle"]["implement"]
    if not section["enabled"]:
        return None, None
    from gz.msgs10.double_pb2 import Double

    return ImplementModel(section, ground), node.advertise(IMPLEMENT_LIFT_TOPIC, Double)


def _build_wheel_model(
    vehicle: WheeledProperties, models: VehicleModels
) -> WheeledVehicleModel:
    """Wheel forces of our vehicle and of the opponents that need them."""
    dynamic = sum(opponent.dynamic for opponent in models.opponents)
    return WheeledVehicleModel(vehicle, models.ground, vehicles=1 + dynamic)


# Scoring --------------------------------------------------------------------


def _build_evaluation(run: WheeledRun, pipeline: SensorPipeline) -> RunEvaluation:
    return RunEvaluation(
        run.settings,
        run.vehicle.mass_kg * GRAVITY_MPS2,
        MissionRunner(run.settings["mission"]),
        run.recorder.log_vector,
        pipeline.imu_bias.current,
    )


def _build_health(run: WheeledRun, models: VehicleModels) -> RunHealth:
    ground = models.ground
    return RunHealth(
        HealthThresholds.from_settings(run.settings["health"]),
        ground_height_m=lambda x, y: float(ground.height(np.array(x), np.array(y))),
        ground_half_m=run.prepared.scene.get("ground_size_m", 100.0) / 2,
        weight_n=None,
        own_models=frozenset({run.vehicle.model_name}),
        wheeled=True,
        vehicles=frozenset(o.name for o in models.opponents),
    )


# Gazebo ---------------------------------------------------------------------


def _barrier(settings: dict[str, Any]) -> str:
    """How Gazebo waits for Python. Wheeled robots always run in lockstep."""
    barrier = lockstep_barrier(settings)
    if barrier is None:
        raise ValueError("wheeled robots need simulation.lockstep")
    return barrier


def _build_orderer(
    settings: dict[str, Any],
    pipeline: SensorPipeline,
    ingress: MessageIngress,
    models: VehicleModels,
) -> LockstepOrderer:
    """Fixed message order, so repeated runs give equal results."""
    periods = scheduled_periods_ns(settings, pipeline)
    if models.trailer is not None:
        # The trailer's joint angles arrive at every physics step.
        periods[TRAILER_KIND] = float(step_ns(settings))
    for kind in models.opponent_kinds:
        periods[kind] = opponent_period_ns(settings)
    return LockstepOrderer(
        ingress, periods, step_ns(settings), publisher_kinds=models.opponent_kinds
    )


def _topics(run: WheeledRun, models: VehicleModels) -> list[tuple[str, str, str]]:
    """``(message type, topic, kind)`` of every message the mission reads."""
    # Poses only move obstacles in Rerun. Without moving obstacles they cost
    # ~0.2 ms per period for nothing.
    topics = [
        topic
        for topic in subscriptions(run.settings["sensors"], False)
        if topic[2] != "poses" or run.prepared.scene.get("moving_obstacles")
    ]
    for opponent in models.opponents:
        topic = OPPONENT_ODOMETRY_TOPIC.format(name=opponent.name)
        kind = OPPONENT_KIND_PREFIX + opponent.name
        topics.append(("odometry_pb2.Odometry", topic, kind))
    if models.trailer is not None:
        topics.append(("model_pb2.Model", TRAILER_JOINT_TOPIC, TRAILER_KIND))
    return topics


def _gazebo_command(run: WheeledRun) -> list[str]:
    return gz_sim_command(
        run.prepared.world,
        paused=True,
        headless=run.args.headless,
        render_sensors=run.config.render_sensors,
    )
