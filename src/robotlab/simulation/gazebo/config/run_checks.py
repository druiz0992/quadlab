"""Limits of the world, simulation, control, and algorithm settings.

Each function receives all the settings and raises ValueError at the first
problem. To add a check, write a function and add it to ``CHECKS``.
"""

from collections.abc import Callable

from ....core.health import HealthThresholds
from ...fixed_wing import DEFAULT_COEFFICIENTS
from ..plugins import BARRIERS
from ..stepping import steps_per_period
from . import sensor_checks, vehicle_checks
from .primitives import Settings, number

MAX_LATENCY_S = 0.5
# ``mission.type``; control/references.py builds the path for each type.
MISSION_TYPES = (
    "none",
    "hold",
    "step",
    "waypoints",
    "circle",
    "figure_eight",
    "chirp",
    "doublet",
)
# ``algorithms.record_bus``; experiments/harness/replay_log.py records them.
RECORD_MODES = ("off", "light", "all")
# ``failsafe.low_battery.action``; done by experiments/multirotor/failsafe.py.
LOW_BATTERY_ACTIONS = ("warn", "land", "return_and_land")


def check_wind(data: Settings) -> None:
    """Gust size, and times no shorter than the simulator can follow."""
    wind = data["wind"]
    if wind["gust_amplitude_fraction"] > 1:
        raise ValueError("Wind gust amplitude fraction must be in [0, 1]")
    if wind["rise_time_s"] < 1e-6:
        raise ValueError("Wind rise_time_s must be at least 1e-6")
    if wind["random_update_period_s"] < data["simulation"]["step_s"]:
        raise ValueError(
            "Wind random_update_period_s must be at least the physics step"
        )


def check_battery(data: Settings) -> None:
    """Charge and efficiency are fractions, at most 1."""
    for key in ("initial_soc", "powertrain_efficiency"):
        if data["battery"][key] > 1:
            raise ValueError(f"battery.{key} must be in (0, 1]")


def check_turbulence(data: Settings) -> None:
    """Turbulence needs wind, and cannot change faster than the physics."""
    turbulence = data["wind"]["turbulence"]
    if turbulence["enabled"] and not data["wind"]["enabled"]:
        raise ValueError("wind.turbulence requires wind.enabled")
    if turbulence["update_period_s"] < data["simulation"]["step_s"]:
        raise ValueError("Turbulence update_period_s must be at least the physics step")


def check_lockstep(data: Settings) -> None:
    """Lockstep needs two physics steps per odometry sample.

    For example, 2 ms steps allow odometry up to 250 Hz. A real-time factor
    of 0 (as fast as possible) needs lockstep.
    """
    simulation = data["simulation"]
    if simulation["lockstep"]:
        steps = steps_per_period(
            1 / data["control"]["odometry_rate_hz"], simulation["step_s"]
        )
        if steps < 2:
            # Measured with gz-sim 8: when told to run a single step, it never
            # sends the odometry message lockstep waits for, so the run stops.
            raise ValueError(
                "Lockstep needs at least two physics steps per odometry period; "
                "lower control.odometry_rate_hz or simulation.step_s"
            )
    elif simulation["real_time_factor"] == 0:
        raise ValueError("real_time_factor 0 (unlimited) requires simulation.lockstep")


def check_aerodynamics(data: Settings) -> None:
    """Limits of the rotor lift gain and of the vortex-ring thrust loss."""
    aero = data["aerodynamics"]
    if aero["translational_lift"]["max_gain"] > 1:
        raise ValueError("aerodynamics.translational_lift.max_gain must be <= 1")
    if aero["vortex_ring"]["thrust_loss"] >= 1:
        raise ValueError("aerodynamics.vortex_ring.thrust_loss must be in [0, 1)")


def check_temperature(data: Settings) -> None:
    """Outside air between -40 and 60 °C."""
    if not -40 <= data["environment"]["ambient_temperature_c"] <= 60:
        raise ValueError("environment.ambient_temperature_c must be in [-40, 60] °C")


def check_wing_coefficients(data: Settings) -> None:
    """Only the wing model's own coefficients, each a finite number."""
    coefficients = data["fixed_wing"]["coefficients"]
    unknown = set(coefficients) - set(DEFAULT_COEFFICIENTS)
    if unknown:
        raise ValueError(f"Unknown fixed_wing coefficients: {sorted(unknown)}")
    for key, value in coefficients.items():
        number(value, f"fixed_wing.coefficients.{key}")


def check_mission(data: Settings) -> None:
    """Mission type and the settings that type needs."""
    mission = data["mission"]
    kind = mission["type"]
    if kind not in MISSION_TYPES:
        raise ValueError(f"mission.type must be one of {MISSION_TYPES}")
    if mission["yaw_mode"] not in ("fixed", "path"):
        raise ValueError("mission.yaw_mode must be fixed or path")
    if mission["axis"] not in ("x", "y", "z"):
        raise ValueError("mission.axis must be x, y, or z")
    if kind == "waypoints" and not mission["waypoints_m"]:
        raise ValueError("mission type waypoints needs waypoints_m")
    if kind == "figure_eight" and mission["yaw_mode"] == "path":
        raise ValueError("figure_eight supports yaw_mode fixed only")
    if mission["frequency_end_hz"] < mission["frequency_start_hz"]:
        raise ValueError("mission chirp frequency_end_hz must be >= frequency_start_hz")


def check_health(data: Settings) -> None:
    """Limits used to decide whether a run went wrong."""
    HealthThresholds.from_settings(data["health"])


def check_lockstep_barrier(data: Settings) -> None:
    """One of the known ways to wait for Gazebo."""
    if data["simulation"]["lockstep_barrier"] not in BARRIERS:
        raise ValueError(f"simulation.lockstep_barrier must be one of {BARRIERS}")


def check_algorithms(data: Settings) -> None:
    """Recording mode, and which state the controller receives."""
    algorithms = data["algorithms"]
    if algorithms["record_bus"] not in RECORD_MODES:
        raise ValueError(f"algorithms.record_bus must be one of {RECORD_MODES}")
    if algorithms["control_state_source"] not in ("truth", "estimate"):
        raise ValueError("algorithms.control_state_source must be truth or estimate")
    if algorithms["control_state_source"] == "estimate" and not algorithms["estimator"]:
        raise ValueError("Estimate-driven control needs algorithms.estimator")
    if algorithms["sensor_filters"]["control"] and not (
        algorithms["control_state_source"] == "estimate"
    ):
        raise ValueError(
            "algorithms.sensor_filters.control has no effect while the controller "
            "flies on the truth; set control_state_source to estimate"
        )


def check_failsafe(data: Settings) -> None:
    """Low-battery action; it warns first and lands later."""
    failsafe = data["failsafe"]["low_battery"]
    if not failsafe["enabled"]:
        return
    if failsafe["action"] not in LOW_BATTERY_ACTIONS:
        raise ValueError(f"failsafe action must be one of {LOW_BATTERY_ACTIONS}")
    if not data["battery"]["enabled"]:
        raise ValueError("failsafe.low_battery requires battery.enabled")
    if failsafe["land_remaining_pct"] > failsafe["warn_remaining_pct"]:
        raise ValueError(
            "failsafe land_remaining_pct must not exceed warn_remaining_pct"
        )


def check_keyboard_effects(data: Settings) -> None:
    """Rotors that exist, and fractions at most 1."""
    effects = data["keyboard_effects"]
    # An empty rotor list means the built-in layout with four rotors.
    rotor_count = len(data["vehicle"]["rotors"]) or 4
    if max(effects["motor_stop_rotor"], effects["damaged_rotor"]) >= rotor_count:
        raise ValueError(f"keyboard_effects rotors must be below {rotor_count}")
    if effects["battery_drain_fraction"] > 1:
        raise ValueError("keyboard_effects.battery_drain_fraction must be in [0, 1]")
    if effects["damaged_thrust_fraction"] >= 1:
        raise ValueError("keyboard_effects.damaged_thrust_fraction must be in [0, 1)")


def check_schema_version(data: Settings) -> None:
    """Only version 1 exists."""
    if data["schema_version"] != 1:
        raise ValueError("Unsupported drone schema_version")


def check_randomization(data: Settings) -> None:
    """Random changes stay below 100 %, so no property can reach zero.

    Random draws stop at three standard deviations (3σ).
    """
    for key in (
        "mass_fraction_std",
        "inertia_fraction_std",
        "rotor_thrust_fraction_std",
        "rotor_moment_fraction_std",
        "motor_time_constant_fraction_std",
    ):
        if data["randomization"][key] >= 1 / 3:
            raise ValueError(
                f"randomization.{key} must be below 1/3 (draws truncate at 3σ)"
            )


def check_physics_step(data: Settings) -> None:
    """The physics step is at most 10 ms."""
    if data["simulation"]["step_s"] > 0.01:
        raise ValueError("Simulation step_s must be <= 0.01")


def check_command_timing(data: Settings) -> None:
    """A new command must arrive before the previous one expires."""
    control = data["control"]
    lifetime_s = control["command_lifetime_sim_s"]
    if not 20 <= control["odometry_rate_hz"] <= 1 / data["simulation"]["step_s"]:
        raise ValueError("Odometry rate must be between 20 Hz and physics rate")
    if not 1 / control["odometry_rate_hz"] < lifetime_s <= 1:
        raise ValueError("Command lifetime must exceed odometry interval and be <= 1 s")
    if 1 / control["publish_rate_hz"] >= lifetime_s:
        raise ValueError("Publication interval must be shorter than command lifetime")


def check_control_rates(data: Settings) -> None:
    """Rates of the control loops, and the longest delay allowed.

    The position loop runs every whole number of control ticks: with
    control at 100 Hz, position may run at 50 or 25 Hz but not at 30 Hz.
    """
    control = data["control"]
    rate = control["control_rate_hz"]
    if not 10 <= rate <= control["odometry_rate_hz"]:
        raise ValueError("control_rate_hz must be between 10 Hz and odometry_rate_hz")
    if 1 / rate >= control["command_lifetime_sim_s"]:
        raise ValueError("Control period must be shorter than command lifetime")
    position = control["position_rate_hz"]
    if position is not None:
        ratio = rate / position
        if position < 10 or position > rate or abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                "position_rate_hz must be >= 10 Hz and divide control_rate_hz"
            )
    for key in ("state_latency_s", "command_latency_s"):
        if control[key] > MAX_LATENCY_S:
            raise ValueError(f"{key} must be at most {MAX_LATENCY_S} s")
    if rate > control["publish_rate_hz"] and not control["publish_on_send"]:
        raise ValueError(
            "control_rate_hz above publish_rate_hz requires publish_on_send: "
            "otherwise most commands are superseded before publication"
        )


# Run in this order. When a file has several problems, the first is reported.
def check_race(data: Settings) -> None:
    """Opponents' messages must fit the rhythm of the drone's own."""
    ratio = data["control"]["odometry_rate_hz"] / data["race"]["opponent_rate_hz"]
    if data["race"]["opponents"] and abs(ratio - round(ratio)) > 1e-9:
        raise ValueError("race.opponent_rate_hz must divide control.odometry_rate_hz")


CHECKS: tuple[Callable[[Settings], None], ...] = (
    sensor_checks.check_gps_dropout,
    check_wind,
    check_battery,
    check_turbulence,
    sensor_checks.check_lidar_channels,
    sensor_checks.check_rangefinder,
    sensor_checks.check_optical_flow,
    sensor_checks.check_battery_monitor,
    check_lockstep,
    check_aerodynamics,
    check_temperature,
    check_wing_coefficients,
    vehicle_checks.check_motor_efficiency,
    sensor_checks.check_gps_receiver,
    sensor_checks.check_imu,
    sensor_checks.check_lidar_returns,
    check_mission,
    check_race,
    check_health,
    check_lockstep_barrier,
    check_algorithms,
    check_failsafe,
    check_keyboard_effects,
    check_schema_version,
    vehicle_checks.check_center_of_mass,
    check_randomization,
    vehicle_checks.check_inertia,
    sensor_checks.check_view_ranges,
    sensor_checks.check_camera_lens,
    sensor_checks.check_lidar_samples,
    check_physics_step,
    sensor_checks.check_sensor_rates,
    check_command_timing,
    check_control_rates,
    vehicle_checks.check_rotors,
)


def check_settings(data: Settings) -> None:
    """Run every check in ``CHECKS``; raises ValueError at the first problem.

    The settings must already have passed ``validate_tree`` (schema.py).
    """
    for check in CHECKS:
        check(data)
