"""Build the parts of a drone mission before Gazebo starts.

``build_parts`` is the entry point. It builds four groups, in this order:

1. ``VehicleModels``: what acts on the drone (motors, wind, payload, ...);
2. the sensor pipeline and the keyboard effects;
3. ``Algorithms``: your estimator and controller, and their logs;
4. ``Scoring``: metrics and the health verdict.

To add a part: write a small ``_build_...`` function, add its result to the
group it belongs to, and pass it on in ``build_parts``.

An optional part is None when it is switched off in the settings.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ...core.gates import GateCourse
from ...core.measurements import GpsReading
from ...evaluation.health import HealthThresholds, RunHealth
from ...simulation.esc import EscModel
from ...simulation.gazebo.actuators import RotorThrustControl
from ...simulation.gazebo.body_drag import body_force
from ...simulation.gazebo.config import DroneConfig, sample_timing_warnings
from ...simulation.gazebo.ingress import (
    LockstepOrderer,
    MessageIngress,
    gz_sim_command,
    subscriptions,
)
from ...simulation.gazebo.odometry import OdometryVelocityFix
from ...simulation.gazebo.payload import PayloadControl, Winch
from ...simulation.gazebo.stepping import TrackedNode
from ...simulation.gazebo.wind import WindCommands, dynamic_wind
from ...simulation.gazebo.world import reference_from_world
from ...simulation.moving_obstacles import MovingObstacleCommands
from ...simulation.powertrain import Powertrain
from ..common.gazebo_helpers import scheduled_periods_ns, step_ns
from ..common.mission import MissionRunner
from ..common.mission_setup import build_pipeline, recorder_headless
from ..common.run_setup import PreparedWorld, RunMode
from ..common.sensor_pipeline import SensorPipeline, TruthSnapshot
from ..harness.algorithm_debug import AlgorithmDebugLog
from ..harness.algorithms import AlgorithmStack, build_algorithm_stack
from ..harness.replay_log import ReplayRecorder
from ..harness.run_evaluation import RunEvaluation
from .effect_toggles import EffectToggles
from .failsafe import BatteryFailsafe
from .keyboard_flight import keyboard_effects
from .mission_loop import MissionParts
from .race import DroneRace, build_race, race_topics
from .takeoff import TakeoffSequence
from .vehicle_forces import ExternalForces

if TYPE_CHECKING:  # run.py imports this package
    from ..run import GazeboConfig

GRAVITY_MPS2 = 9.81


@dataclass(frozen=True)
class DroneRun:
    """What every builder may need: options, settings, world, connections.

    ``config`` is the nominal vehicle, the one algorithms know.
    ``prepared.true_config`` is the vehicle Gazebo simulates (it differs
    with randomization). ``truth`` is for sensor and fault models only,
    never for estimators.
    """

    args: "GazeboConfig"
    config: DroneConfig
    prepared: PreparedWorld
    mode: RunMode
    barrier: str | None
    keyboard: Any | None
    command_source: Callable[[float], Any] | None
    powertrain: Powertrain
    recorder: Any
    node: TrackedNode
    truth: TruthSnapshot

    @property
    def settings(self) -> dict[str, Any]:
        """The nominal settings (same structure as ``DEFAULTS``)."""
        return self.config.data

    @property
    def true_weight_n(self) -> float:
        """Weight of the simulated vehicle (N)."""
        return self.prepared.true_config.properties.mass * GRAVITY_MPS2

    @property
    def ground_half_m(self) -> float:
        """Half the side of the ground plane (m); beyond it nothing collides."""
        return self.prepared.scene.get("ground_size_m", 100.0) / 2

    def ground_height_m(self, x: float, y: float) -> float:
        """Ground height (m) at world x, y (m)."""
        terrain = self.prepared.terrain
        return 0.0 if terrain is None else float(terrain.height(x, y))


@dataclass(frozen=True)
class VehicleModels:
    """Everything that acts on the drone or its surroundings.

    The drone is driven by ``actuator`` (rotor thrusts) in rotor-thrust mode
    and by ``publisher`` (velocity commands) otherwise; the other is None.
    """

    esc: EscModel
    actuator: RotorThrustControl | None
    publisher: Any | None
    wind_control: WindCommands | None
    payload: PayloadControl | None
    winch: Winch | None
    moving: MovingObstacleCommands | None
    forces: ExternalForces


@dataclass(frozen=True)
class Algorithms:
    """The estimator and controller plug-ins, and what they write."""

    stack: AlgorithmStack
    debug: AlgorithmDebugLog
    replay: ReplayRecorder | None


@dataclass(frozen=True)
class Scoring:
    """Metrics and health verdict. Both use the truth and never feed the
    flight. ``mission`` is the path to follow."""

    mission: MissionRunner
    evaluation: RunEvaluation
    health: RunHealth


def build_recorder(
    args: "GazeboConfig", config: DroneConfig, world: Path, output: Path
) -> Any:
    """The Rerun recorder; opens the viewer unless the run is headless.
    With ``--no-recording``, a stand-in that does nothing."""
    if not args.recording:
        from ...visualization.null_recorder import NullRecorder

        return NullRecorder()
    from ...visualization.gazebo_rerun import GazeboRerunRecorder

    settings = config.data
    flow = settings["sensors"]["optical_flow"]
    rotor_mode = args.keyboard or args.control_mode == "rotor-thrust"
    return GazeboRerunRecorder(
        world,
        output,
        None if rotor_mode else args.target,
        recorder_headless(args),
        body_size=settings["vehicle"]["body_size_m"],
        optical_flow_mount=flow["mount"] if flow["enabled"] else None,
    )


def build_parts(run: DroneRun) -> MissionParts:
    """Build every part of the mission and subscribe to Gazebo's topics.

    Prints calibration and sample-timing warnings.
    """
    models = _build_vehicle_models(run)

    def current_wind() -> NDArray[np.float64]:
        return _current_wind(run.settings["wind"], models.wind_control)

    pipeline = build_pipeline(
        run.config,
        run.prepared,
        recorder=run.recorder,
        powertrain=run.powertrain,
        truth=run.truth,
        current_wind=current_wind,
    )
    for warning in pipeline.calibration_warnings + sample_timing_warnings(run.settings):
        print(f"Warning: {warning}")
    course = None if run.args.world else GateCourse.from_scene(run.prepared.scene)
    race = build_race(run.settings, course, run.node)
    effects = _build_effects(run, models, pipeline)
    algorithms = _build_algorithms(run, pipeline, course)
    scoring = _build_scoring(run, pipeline, algorithms.stack, race)
    ingress = MessageIngress()
    ingress.subscribe(
        run.node,
        subscriptions(run.settings["sensors"], pipeline.esc_telemetry.enabled)
        + race_topics(run.settings),
    )
    return _collect(
        run, models, current_wind, pipeline, effects, algorithms, scoring, ingress, race
    )


def _collect(
    run: DroneRun,
    models: VehicleModels,
    current_wind: Callable[[], NDArray[np.float64]],
    pipeline: SensorPipeline,
    effects: EffectToggles | None,
    algorithms: Algorithms,
    scoring: Scoring,
    ingress: MessageIngress,
    race: DroneRace | None,
) -> MissionParts:
    """Hand the groups to the mission loop. Only names, no logic."""
    return MissionParts(
        # The run
        args=run.args,
        config=run.config,
        true_config=run.prepared.true_config,
        randomization_draws=run.prepared.randomization_draws,
        output=run.prepared.output,
        rotor_mode=run.mode.rotor_mode,
        lockstep=run.mode.lockstep,
        keyboard=run.keyboard,
        command_source=run.command_source,
        recorder=run.recorder,
        truth=run.truth,
        terrain=run.prepared.terrain,
        ground_half_m=run.ground_half_m,
        # Gazebo
        node=run.node,
        barrier=run.barrier,
        ingress=ingress,
        orderer=_build_orderer(run, pipeline, ingress),
        command=_gazebo_command(run),
        odometry_fix=OdometryVelocityFix(),
        # The vehicle and its surroundings
        powertrain=run.powertrain,
        esc=models.esc,
        actuator=models.actuator,
        publisher=models.publisher,
        wind_control=models.wind_control,
        current_wind=current_wind,
        payload=models.payload,
        winch=models.winch,
        moving=models.moving,
        forces=models.forces,
        effects=effects,
        race=race,
        # Sensors, algorithms, and scoring
        pipeline=pipeline,
        stack=algorithms.stack,
        debug=algorithms.debug,
        replay=algorithms.replay,
        mission=scoring.mission,
        evaluation=scoring.evaluation,
        health=scoring.health,
        takeoff=_build_takeoff(run),
        failsafe=_build_failsafe(run.settings),
    )


# Vehicle and surroundings ---------------------------------------------------


def _build_vehicle_models(run: DroneRun) -> VehicleModels:
    settings, node = run.settings, run.node
    esc = _build_esc(run)
    needs_force = ExternalForces.needed(settings)
    return VehicleModels(
        wind_control=_build_wind(run),
        esc=esc,
        actuator=_build_actuator(run, esc) if run.mode.rotor_mode else None,
        publisher=None if run.mode.rotor_mode else _velocity_publisher(node),
        payload=_build_payload(run),
        winch=_build_winch(run),
        moving=_build_moving_obstacles(run),
        forces=ExternalForces(
            settings, body_force(node) if needs_force else None, run.recorder
        ),
    )


def _build_wind(run: DroneRun) -> WindCommands | None:
    """Publisher for changing wind; None if Gazebo's fixed wind is enough.

    Keyboard flight can switch the wind on and off, so it needs the
    publisher for fixed wind too.
    """
    wind = run.settings["wind"]
    if dynamic_wind(wind) or (run.args.keyboard and wind["enabled"]):
        return WindCommands(run.node, wind)
    return None


def _current_wind(
    wind: dict[str, Any], wind_control: WindCommands | None
) -> NDArray[np.float64]:
    """Wind at the drone (m/s, world axes): the latest command, else the
    fixed wind from the settings, else zero."""
    if wind_control is not None:
        return np.asarray(wind_control.velocity_enu_mps)
    return np.asarray(wind["velocity_enu_mps"] if wind["enabled"] else [0.0] * 3)


def _build_esc(run: DroneRun) -> EscModel:
    """Motor speed controller; its clock is the latest simulation time."""
    vehicle, truth = run.config.properties, run.truth

    def clock_ns() -> int | None:
        return None if truth.sim_time_s is None else round(truth.sim_time_s * 1e9)

    # Thrust = coefficient × speed², so this is the top rotor speed (rad/s).
    max_speed = (vehicle.max_rotor_thrust / vehicle.thrust_coefficient) ** 0.5
    return EscModel(run.settings["motors"]["esc"], max_speed, clock_ns=clock_ns)


def _build_actuator(run: DroneRun, esc: EscModel) -> RotorThrustControl:
    powertrain = run.powertrain if run.powertrain.enabled else None
    return RotorThrustControl(run.node, run.config.properties, powertrain, esc=esc)


def _velocity_publisher(node: TrackedNode) -> Any:
    from gz.msgs10.twist_pb2 import Twist

    return node.advertise("/drone/cmd_vel", Twist)


def _build_payload(run: DroneRun) -> PayloadControl | None:
    payload = run.settings["payload"]
    return PayloadControl(run.node, payload) if payload["enabled"] else None


def _build_winch(run: DroneRun) -> Winch | None:
    payload = run.settings["payload"]
    if payload["enabled"] and payload["tether"]["enabled"]:
        return Winch(run.node, payload["tether"])
    return None


def _build_moving_obstacles(run: DroneRun) -> MovingObstacleCommands | None:
    """Keyboard flight can spawn moving objects (key 7), so it always has one."""
    obstacles = run.prepared.scene.get("moving_obstacles", [])
    if obstacles or run.keyboard is not None:
        return MovingObstacleCommands(run.node, obstacles)
    return None


def _build_effects(
    run: DroneRun, models: VehicleModels, pipeline: SensorPipeline
) -> EffectToggles | None:
    """Keys that switch faults and wind during keyboard flight."""
    if run.keyboard is None:
        return None
    return keyboard_effects(
        run.keyboard,
        run.settings,
        node=run.node,
        recorder=run.recorder,
        moving=models.moving,
        payload=models.payload,
        powertrain=run.powertrain,
        wind_control=models.wind_control,
        pipeline=pipeline,
        truth=run.truth,
        sim_time_s=lambda: run.truth.sim_time_s or 0.0,
    )


# Flight logic ---------------------------------------------------------------


def _build_takeoff(run: DroneRun) -> TakeoffSequence | None:
    """Automatic take-off when a Python-controlled drone starts on the ground."""
    simulation, pilot = run.settings["simulation"], run.settings["pilot"]
    if not (run.mode.rotor_mode and simulation["start_on_ground"]):
        return None
    x, y, _ = simulation["spawn_position_m"]
    # The take-off altitude counts from the ground below the drone.
    altitude_m = run.ground_height_m(x, y) + pilot["takeoff_altitude_m"]
    return TakeoffSequence(altitude_m, pilot["takeoff_climb_mps"])


def _build_failsafe(settings: dict[str, Any]) -> BatteryFailsafe | None:
    """Fly home and land on low battery."""
    failsafe = settings["failsafe"]["low_battery"]
    if not failsafe["enabled"]:
        return None
    home_xy_m = settings["simulation"]["spawn_position_m"][:2]
    return BatteryFailsafe(failsafe, home_xy_m, settings["battery"]["cells"])


# Algorithms and scoring -----------------------------------------------------


def _build_algorithms(
    run: DroneRun, pipeline: SensorPipeline, course: GateCourse | None
) -> Algorithms:
    settings, output = run.settings, run.prepared.output
    debug = AlgorithmDebugLog(
        output / "algorithm-debug.jsonl", rerun=run.recorder.log_algorithm_debug
    )
    record_mode = settings["algorithms"]["record_bus"]
    recording = record_mode != "off"
    # Estimators and controllers are not allowed with --world (run_setup.py),
    # so the GPS origin is not used there.
    reference = (
        GpsReading(0, 0, 0)
        if run.args.world
        else reference_from_world(run.prepared.world)
    )
    stack = build_algorithm_stack(
        settings,
        run.config.properties,
        reference,
        pipeline.bus_kinds(),
        rotor_mode=run.mode.rotor_mode,
        log=debug,
        need_bus=recording,
        course=course,
    )
    replay = None
    if recording:
        replay = ReplayRecorder(
            output / "replay.jsonl",
            record_mode,
            settings,
            stack.context,
            run.true_weight_n,
        )
    return Algorithms(stack=stack, debug=debug, replay=replay)


def _build_scoring(
    run: DroneRun,
    pipeline: SensorPipeline,
    stack: AlgorithmStack,
    race: DroneRace | None,
) -> Scoring:
    settings = run.settings
    mission = MissionRunner(settings["mission"])
    return Scoring(
        mission=mission,
        evaluation=RunEvaluation(
            settings,
            run.true_weight_n,
            mission,
            run.recorder.log_vector,
            pipeline.imu_bias.current,
            # Controllers that fly their own route score against it instead.
            tracking_reference=getattr(stack.controller, "tracking_reference", None),
        ),
        health=RunHealth(
            HealthThresholds.from_settings(settings["health"]),
            ground_height_m=run.ground_height_m,
            ground_half_m=run.ground_half_m,
            weight_n=run.true_weight_n,
            vehicles=(
                frozenset(s.name for s in race.opponents.values())
                if race is not None
                else frozenset()
            ),
        ),
    )


# Gazebo ---------------------------------------------------------------------


def _build_orderer(
    run: DroneRun, pipeline: SensorPipeline, ingress: MessageIngress
) -> LockstepOrderer | None:
    """Fixed message order in lockstep, so repeated runs give equal results."""
    if not run.mode.lockstep:
        return None
    settings = run.settings
    periods = scheduled_periods_ns(settings, pipeline)
    opponents = frozenset(kind for _, _, kind in race_topics(settings))
    for kind in opponents:
        periods[kind] = 1e9 / settings["race"]["opponent_rate_hz"]
    return LockstepOrderer(
        ingress, periods, step_ns(settings), publisher_kinds=opponents
    )


def _gazebo_command(run: DroneRun) -> list[str]:
    return gz_sim_command(
        run.prepared.world,
        paused=run.mode.lockstep,
        headless=run.args.headless,
        render_sensors=run.config.render_sensors,
    )
