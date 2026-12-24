# 7. Algorithms, missions, metrics, and batch experiments

This document covers the test harness for your own estimation and control
algorithms: how they plug in, what they receive, what they fly, how they are
scored, and how to run sweeps with regression baselines. Simulator models
are in [2 Simulation](2_simulation.md) and [3 Configuration](3_configuration.md);
the built-in controller and EKF are in [4 Control](4_control.md) and
[5 Estimation](5_estimation.md).

```text
Gazebo sensors ─▶ error/fault models ─▶ sensor bus ─▶ estimator ─┐
                                        (delay, offsets)          │ estimate
Gazebo odometry (truth) ─┬──────────────────────────────▶ control state ─▶ controller ─▶ rotor thrusts
                         │                  (truth or estimate)        ▲
                         └─▶ evaluation (metrics.json)    mission reference
```

Truth is used in three places only: to synthesize measurements (inside the
sensor models), to drive simulator physics, and to score runs afterwards
(`evaluation/`). It never reaches the bus or an algorithm, and the
controller only receives it when `control_state_source` is `truth`.

## Algorithm plug-ins (`algorithms`)

| Key | Default | Meaning |
| --- | --- | --- |
| `estimator` | "" | "" (none), `gps_imu_ekf` or `filter` (built-in), or `package.module:Class` |
| `estimator_options` | {} | Passed to the estimator; built-in default: the `ekf` section |
| `controller` | "" | "" or `manual` (built-in), or `package.module:Class` |
| `controller_options` | {} | Passed to the controller; built-in default: the `controller` section |
| `control_state_source` | truth | `truth` or `estimate` (needs an estimator) |
| `max_estimate_age_s` | 0.1 | Older estimate at a control tick stops the mission (`StaleEstimate`) |
| `evaluation_rate_hz` | 50 | Rate at which estimates are scored |
| `evaluation_start_s` | 2 | Estimates in the first seconds are not scored (convergence) |
| `record_bus` | off | Record bus deliveries and truth for offline replay: `off`, `light` (all streams but camera and lidar), `all` ([Offline replay](#offline-replay)) |
| `observers` | [] | Extra estimators run beside `estimator`, scored but never driving control: `{"name", "estimator", "estimator_options"}` each ([Observer estimators](#observer-estimators)) |

Plug-ins are constructed as `cls(context, options)`.
`context` is an `AlgorithmContext` (`core/algorithms.py`):
- the local navigation origin (`gps_reference`),
- the **nominal** vehicle properties (`vehicle`), as designed, not the
  randomized truth,
- one `SensorDescription` per enabled stream: frame ID, nominal rate, and
  mount position and quaternion, as from a calibration file; for the
  camera also `camera`, a `CameraCalibration` (`core/camera.py`): image
  size, `fx`/`fy`/`cx`/`cy` in pixels (OpenCV convention: u right, v down,
  pixel centres at integers, principal point at the image centre),
  lens type, Brown–Conrady `k1 k2 k3 p1 p2` (`matrix`, `distortion` in
  OpenCV order, and `project()` for points in the optical frame),
  exposure time, and rolling-shutter readout. Frame latency is not
  included. These are the exact simulated values, i.e. a perfect
  calibration.

Sensor axes follow Gazebo (a camera's x forward, y left, z up); the
optical frame is z forward, x right, y down (`SENSOR_FROM_OPTICAL`).
`extrinsics(source, target, source_optical=False)` gives `(R, t)` with
`p_target = R p_source + t` between any two sensors, e.g.
`extrinsics(context.sensors["camera"], context.sensors["imu"],
source_optical=True)` is the camera-to-IMU transform for visual-inertial
odometry. Wide-angle lenses report the small-angle focal length
`width / fov`; `project()` is pinhole only.

It deliberately excludes simulator truth and the configured error models.

`context.log(name, sim_time_ns, values, labels=None)` is the plug-ins'
**debug channel** for their own time series (innovations, internal states,
gains). Entries go to `algorithm-debug.jsonl` (`name`, `sim_time_ns`,
`values`, `labels`) and to Rerun under `algorithms/<name>` in Gazebo runs,
and to the replay output offline. Stamp each entry with the sample time it
describes. Names use letters, digits, `_ . / -`; values must be finite;
invalid entries raise `ValueError` at the call. The file is only created
when something is logged; `summary.json.algorithm_debug_entries` counts
entries. The built-in EKF logs `gps_imu_ekf/gps` (NIS, accepted) and `gps_imu_ekf/bias`
(accelerometer and gyro bias estimates) at each GPS update.
Option objects are passed through without validation, so plug-ins must
check them.

**Estimator** (`estimation/interface.py`, `StateEstimator`):

```python
class MyEstimator:
    inputs = ("imu", "gps", "baro")              # streams to receive

    def __init__(self, context, options): ...
    def on_sample(self, kind, sample): ...        # one bus Sample, in delivery order
    def latest(self): ...                         # Sample[EstimatedState] or None
    def drain_innovations(self): return []        # Innovation(name, nis, dof, accepted)
    def summary(self): return {}
```

Samples arrive serially on the mission thread, which is deterministic in
lockstep. One stream is always in time order; different streams can
interleave out of time order when their latencies differ (see the sensor
bus below). `EstimatedState` holds any subset of position, velocity,
attitude, accelerometer bias, and gyro bias (absent blocks are None; at
least position or attitude), and optionally a covariance over exactly the
present blocks, in that order, 3 error states each (attitude as a right,
body-axis error), so a full state is 15×15. An attitude-only filter
publishes `EstimatedState(quaternion_xyzw=q, covariance=P3)`; a full one
passes all six arguments as before.

Partial estimates are scored on what they contain: metrics, scenario
reports, and Rerun skip missing blocks; NEES is computed over the present
blocks with known truth, only when a covariance is reported (per degrees
of freedom under `nees.by_dof` if the blocks change during a run).
`estimates.jsonl` writes `null` for absent blocks and covariance.
`control_state_source: estimate` needs position, velocity, and attitude
(else `ValueError`); without a gyro-bias estimate the controller gets raw
gyro rates.

*Migration (2026-10-24):* full-state estimators and existing
`estimates.jsonl` files are unchanged. Code reading estimates must now
allow None blocks, a null covariance, and a covariance smaller than
15×15; the GPS/IMU EKF always publishes the full state.

**Controller** (`control/interface.py`, `RotorController`):

```python
class MyController:
    saturated = False
    def __init__(self, context, options): ...
    @property
    def setpoint_m(self): ...                     # position setpoint or None
    def update_position(self, state, request, dt_s): ...   # position-loop rate
    def update_attitude(self, state): ...         # control rate → rotor thrusts (N)
    def allow_landing(self): ...
```

- `state` is a `ControlState`: position, world velocity, xyzw attitude,
  body rates, and `source` ("truth" or "estimate").
- `request` is a `FlightCommand` (keyboard sticks, take-off climb, failsafe)
  or a `ReferencePoint` (mission).
- Rates and latencies come from the `control` section
  ([4 Control](4_control.md#controller-timing-and-latency)).
- `ControlState.airspeed_mps` is the true body-x airspeed (truth control) or
  the latest delivered pitot reading (estimate control).
- Controllers for vehicles with `fixed_wing` may define `surface_commands()`
  returning aileron, elevator, and rudder deflections in radians. It is read
  after each attitude update and sent to the servos. The quadplane baseline
  autopilot ([4 Control](4_control.md#quadplane-baseline-autopilot)) is the
  example.
- Controllers that fly their own route (not the mission reference) may
  define `tracking_reference(position_m, velocity_world_mps,
  quaternion_xyzw)` returning the `ReferencePoint` they are trying to be at,
  or None. Evaluation then scores tracking (and `tracking_lost`) against it
  instead of the mission, with the true state, and `metrics.json` records
  `control.tracking_reference: "controller"` (otherwise `"mission"`). It
  must only read state; the contract kit checks that. The quadplane
  autopilot is the example (cross-track error to its current path segment).

The built-ins (`ManualRotorController`, `FilterEstimator` running `GpsImuEkf`) follow
exactly these contracts and are the reference examples.

**Estimate-driven control.** With `control_state_source: estimate`, the
controller state comes from the estimator:
- **Position, velocity and attitude:** from the latest estimate.
- **Body rates:** the latest delivered gyro sample, rotated by the declared
  IMU mount, minus the estimated gyro bias.

Before the first estimate, ticks are skipped (at most
`max_estimate_age_s`). After that, an estimate older than the limit at a
control tick ends the run and stops the motors, with
`summary.json.algorithms.max_estimate_age_ms` recording the worst age.
The mission start position and the low-battery failsafe also use the
estimate in this mode, as on a real vehicle.
`configs/algorithms/ekf_observer.json` scores the EKF while flying on truth;
`ekf_in_the_loop.json` flies on it. Both declare the launch point as the
filter's prior.

*Migration (2026-10-25):* the `--ekf` live observer was removed; use
`--drone configs/algorithms/ekf_observer.json`, which runs the same filter
on the sensor bus, scored and replayable.

### Observer estimators

`algorithms.observers` runs several estimators in one live run. Each
entry names an estimator exactly like `estimator` (built-in, `filter`, or
`package.module:Class`, with `estimator_options`; `gps_imu_ekf` without
options uses the `ekf` section) and a unique `name` (letters, digits,
`_`, `-`; not `primary`). Every observer gets the same bus deliveries
as the primary, after it, serially on the mission thread, and is scored
on the same truth; only the primary drives control, Rerun, and the health
verdict, and its outputs are byte-identical with or without observers
(verified in lockstep; `tests/integration/test_gazebo_regression.py`).
`estimator` may be "" to run observers only. Outputs:

| Output | Content |
| --- | --- |
| `observers/<name>/estimates.jsonl` | As `estimates.jsonl` |
| `metrics.json` `observers.<name>` | As the `estimation` section |
| `summary.json` `algorithms.observers.<name>` | Spec, estimate count, `estimator_summary` |
| `algorithm-debug.jsonl` | Observer entries under `observers/<name>/` |
| `comparison.md` | Primary and observers side by side (best error in bold) |

`configs/algorithms/ekf_with_observers.json` adds the IMU and
complementary examples to `ekf_observer.json`. On the 12 s lockstep square
with `sensor_errors.json` the position RMSE was 1.56 m (EKF), 2.18 m (IMU
example), and 1.62 m (complementary). Observers are not recorded for
replay; replay them with `robotlab-replay --estimator`.

### Writing a plug-in: examples and the contract test kit

Start from an example; they are short and commented, and pass the kit. A
predict/update estimator needs only a `RecursiveFilter` class (the filter
rows); nothing has to be copied:

| Example | Selects with | What it does |
| --- | --- | --- |
| `estimation/examples/complementary_estimator.py` | `robotlab.estimation.examples.complementary_estimator:ComplementaryEstimator` | A full plug-in (for estimators that are not predict/update filters), a complementary filter: gyro-integrated attitude pulled towards the accelerometer's gravity direction, GPS-blended position and velocity; fixed reported covariance (NEES not meaningful); logs `complementary/gps_error` |
| `estimation/examples/imu_gps_filter.py` | `filter` with `estimator_options.filter: robotlab.estimation.examples.imu_gps_filter:ImuGpsFilter` | An IMU-driven `RecursiveFilter`: only the mathematics (position/velocity Kalman filter, gyro-integrated attitude, GPS and barometer updates); the shared node does timing, mounts, and conversion ([5 Estimation](5_estimation.md#writing-your-own-filter)) |
| `estimation/examples/wheel_odometry_filter.py` | `filter` with `estimator_options.filter: robotlab.estimation.examples.wheel_odometry_filter:WheelOdometryFilter` | A `RecursiveFilter` driven by wheel encoders: least-squares planar body velocity from the wheels, position and yaw corrected by GPS (wheeled robots) |
| `control/examples/cascaded_pd_rotor_controller.py` | `robotlab.control.examples.cascaded_pd_rotor_controller:CascadedPdRotorController` | Cascaded PD: position → tilt-limited acceleration → desired attitude (geometric attitude error, Lee et al. 2010) → torque → pseudo-inverse allocation over the lift rotors |

Wheeled robots have their own controller contract, example
(`control/examples/speed_yaw_wheeled_controller.py`), and kit check (`check_wheeled_controller`);
estimator plug-ins are shared ([8 Ground vehicles](8_ground_vehicles.md#controllers)).
MuJoCo bipeds have a joint-level contract, example
(`control/examples/pose_hold_legged_controller.py`), and kit check (`check_legged_controller`)
([9 Bipeds](9_bipeds.md#controllers)).

Both reject unknown option keys. Verified in lockstep on the training
square (two laps, 45 s): the example controller tracked with 0.148 m
RMSE (built-in 0.101 m), peak tilt 8.7°, health `ok`; the example
estimator, as observer on the same flight, had 1.4 cm position and 1.4°
attitude RMSE.

`robotlab.testing.plugins` checks a plug-in's contract without Gazebo, in
a unit test:

```python
from robotlab.testing.plugins import check_controller, check_estimator

def test_my_filter():
    report = check_estimator(MyFilter, {"gain": 2.0})
    assert report.final_position_error_m < 0.5

def test_my_controller():
    check_controller(MyController, {})
```

- **`check_estimator`** feeds a seeded synthetic hover (IMU 200 Hz, GPS
  10 Hz, small white noise) and checks: known `inputs`; estimates that are
  `Sample[EstimatedState]`, never ahead of the newest sample and never
  going back in time; finite values, unit quaternion, symmetric positive
  semi-definite covariance; valid innovations and `context.log` entries;
  a JSON-serializable `summary()`; identical results on a second run.
- **`check_controller`** runs the hover reference on the nominal vehicle
  and checks: one finite, non-negative thrust per rotor, within the limit
  unless `saturated` is set; total thrust within 10 % of the weight;
  a valid `setpoint_m`; `allow_landing()`; identical results on a rerun
  (the rerun also calls an optional `tracking_reference` every tick, which
  must return None or a finite `ReferencePoint` and leave the output
  unchanged).

Failures raise `PluginContractError` (an `AssertionError`) with the reason;
exceptions from the plug-in itself propagate unchanged. Passing means the
plug-in fits the harness, not that it is good; judge that with Gazebo runs,
`robotlab-replay`, and batches.

### Estimator scenario suite

`robotlab.testing.scenarios` scores an estimator against known truth on
seeded synthetic data (no Gazebo), with any selection of sensors:

```python
report = run_scenario(MyFilter, options, SCENARIOS["circle"],
                      sensors=("imu", "gps", "magnetometer", "baro"))
assert not report.violations({"position_rmse_m": 0.1})
```

Multirotor scenarios are dynamically feasible: `trajectories.flown` derives
attitude and body rates from the path by differential flatness (Faessler
et al., RA-L 2018, without drag), so the body banks into every turn and the
accelerometer reads thrust only, `(0, 0, |a − g|)`. Paths are sums of
sinusoids (`HarmonicPath`, exact derivatives), heading fixed, constant-rate,
or along the path. `tumbling` rotates a stationary body (a rate table);
`circling` is level and suits ground vehicles only.

A scenario is a truth trajectory (`testing/trajectories.py`), a vehicle
(`multirotor`, or `rover`/`car`/`tractor`), a ray-cast scene, and sensor
settings. `sensors` picks any streams of the [sensor bus](#sensor-bus-and-delivery-timing-sensor_timing)
(default IMU and GPS); the estimator's context holds exactly those, built
as in a Gazebo run (`build_context`), so mounts and rates come from the
configuration. Each kind samples at k · period of simulation time from
t = 0; equal timestamps go in bus priority order (IMU first); sequence
numbers are consecutive per stream.

| Scenario | Truth | What it exposes |
| --- | --- | --- |
| `hover` | level at (0, 0, 1) m, facing east | noise handling, NIS consistency |
| `constant_velocity` | straight, level, (1.5, 0.5, 0) m/s | velocity tracking |
| `circle` | 5 m radius at 2 m/s, banked 4.7°, nose along the path (30 s) | frame and sign errors in a steady turn |
| `figure_eight` | 12 m × 6 m lemniscate in 16 s, climbing ±1 m, nose along the path (40 s) | changing bank and heading |
| `aggressive` | 8 m × 4 m lemniscate in 7 s (up to 36° tilt), yawing at 0.8 rad/s (30 s) | attitude under strong manoeuvres |
| `tumbling` | stationary, roll ±60°, pitch ±45°, yaw 0.5 rad/s (30 s) | attitude-only (AHRS) filters; world yaw is unobservable without a magnetometer |
| `gps_dropout` | `constant_velocity`, no GPS 8–13 s | coasting and recovery |
| `biased_imu` | hover, accel bias (0.15, −0.1, 0.2) m/s², gyro bias (3, −2, 4) mrad/s, no GPS 30–35 s (40 s) | bias learning, seen as drift in the outage |
| `car_circle` | car, 12 m radius at 5 m/s on the ground (30 s) | wheeled sensors (encoders, steering), ground vehicle dynamics |

How each stream is synthesized (`testing/synthetic_sensors.py`). Sensors
RobotLab already synthesizes in Python reuse those models, so they match
Gazebo runs; the others use the configured Gaussian noise
(`noise_stddev`, `bias`). `SENSOR_NOISE` adds modest noise where the
configured default is ideal; a scenario's `settings` (configuration keys,
as in a `configs/` layer) override both.

| Stream | Source |
| --- | --- |
| `imu`, `gps` | Scenario fields: IMU 200 Hz `Rᵀ(a − g)` and body rates plus bias and per-sample noise (`imu_noise`); GPS 10 Hz from 0.1 s, per-axis noise `gps_noise_m`, ENU velocity ± 0.05 m/s, none in `gps_outages_s` |
| `gps_heading` | `GpsHeading` at GPS epochs (none in outages) |
| `baro` | ISA pressure at the mount's altitude above the GPS reference |
| `magnetometer` | Site field from `magnetometer.calibration` (strength, inclination, declination) in sensor axes; no distortions |
| `rangefinder`, `lidar`, `camera` | Ray-cast `SyntheticScene`: ground z = 0 (1 m checkerboard) and a 40 m walled yard with three pillars; lidar points in body axes; pinhole camera only |
| `optical_flow` | `OpticalFlowModel` (flat ground) |
| `airspeed` | `AirspeedSensor`, still air |
| `battery_monitor` | `BatteryMonitor` on a pack drawing `battery_current_a` (open-circuit 3.5–4.2 V per cell, linear in charge) |
| `esc` | `EscTelemetryModel`; thrust `m · (Rᵀ(a − g))_z` shared by the lift rotors, ω = √(T/k) (multirotor only) |
| `wheel_encoders` | `WheelEncoderModel`; rolling without slip, steered wheels along their contact velocity, unsteered ones may slip sideways (wheeled only) |

Each kind has its own RNG, so adding sensors never changes another
stream. The camera ray-casts every pixel (about 36 ms per 320 × 240 frame),
so select it only when needed.

`ScenarioReport` metrics (after `settle_s`, 2 s or 10 s for `biased_imu`):
position, velocity, attitude and tilt RMSE, maximum and final position
error, final bias-error norms, and mean NIS per dof (None without
innovations). `report.violations(limits)` lists metrics above their
limits. Drift metrics: `aligned_position_rmse_m` (ATE after yaw and
translation alignment) and `relative_translation_rmse_m` /
`relative_rotation_rmse_deg` over `rpe_segment_s` (5 s); RPE is
expressed in the estimate's body frame, so heading errors show up in it. The estimator never sees the truth; `initial_truth(scenario)` is
the explicit start state a test may declare as priors.

`tests/unit/estimation/test_estimator_scenarios.py` runs every scenario for
every entry of `CANDIDATES` (`robotlab/testing/candidates.py`). A
`Candidate` has an options builder, per-scenario limits, its `sensors`,
and optionally an NIS band of 0.7–1.3 (`consistent`). To make your filter
a regression test, add a `Candidate` there; a new scenario fails until
every candidate declares limits. To score it without a test, use the
benchmark:

```bash
robotlab-eval-estimators --list                       # candidates and scenarios
robotlab-eval-estimators --output outputs/bench       # all candidates, all scenarios
robotlab-eval-estimators --output outputs/bench-mine --candidates mypkg.bench:CANDIDATES \
  --candidate gps_imu_ekf --candidate my_ekf --scenario circle --check
```

`--candidates module:NAME` loads a `dict[str, Candidate]` of your own;
`--candidate` and `--scenario` narrow the run (default: all). The output
directory (fresh) gets `benchmark.md` (also printed: a status overview,
then one table per scenario with the lowest error in bold) and
`benchmark.json` (every report and violation). Each cell's status is
`pass`, `fail` (limits or NIS band violated), `unchecked` (no limits for
that scenario), `skipped` (sensors the vehicle lacks), or `error` (a
`ValueError` or contract violation; the rest still runs). `--check` exits
with status 1 on any `fail` or `error`. All built-in candidates on all
scenarios take about 65 s. Verified scores (seeded, so exact; IMU and GPS):

| Scenario | `gps_imu_ekf` position RMSE / tilt RMSE / NIS | `complementary` position RMSE / max error |
| --- | --- | --- |
| hover | 4.3 cm / 0.47° / 1.00 | 8.8 cm / 0.24 m |
| constant_velocity | 3.4 cm / 0.37° / 0.93 | 8.4 cm / 0.27 m |
| circle | 3.3 cm / 0.71° / 0.91 (attitude 4.7°) | 8.9 cm / 0.28 m (attitude 91°: starts facing east) |
| figure_eight | 3.8 cm / 0.35° / 0.99 (attitude 1.8°) | 9.7 cm / 0.29 m (tilt 5.2°) |
| aggressive | 3.7 cm / 0.58° / 1.00 (attitude 1.0°) | 16 cm / 0.46 m (tilt 8.7°) |
| tumbling | 4.1 cm / 0.49° / 0.96 (attitude 11.5°) | 8.4 cm / 0.21 m (attitude 0.12°) |
| gps_dropout | 8.7 cm, max 0.29 m | 2.7 m, max 8.5 m |
| biased_imu | 10 cm, max 0.42 m, tilt 1.44° | 1.35 m, max 5.5 m |
| car_circle | 3.6 cm / 0.35° / 0.97 (attitude 1.6°) | 10 cm / 0.25 m (tilt 9.2°) |

The EKF there uses the default `ekf` section with the start pose and the
scenario's GPS noise (0.05 m) declared. Some effects are physical, not
defects: in a hover, yaw is unobservable and horizontal accelerometer bias
is indistinguishable from tilt (0.18 m/s² ≈ 1°); on the drone circle, yaw
is only weakly observable from 0.8 m/s² centripetal acceleration, so the
EKF yaw error (about 2σ of its own covariance at times) dominates attitude
RMSE; the complementary estimator's accelerometer tilt correction assumes the
accelerometer measures gravity, which banked flight and the car's 2 m/s²
centripetal acceleration violate. On `tumbling` the EKF's 11.5° attitude
error is world yaw, unobservable while stationary without a magnetometer;
its yaw covariance shrinks anyway, the known false-observability problem
of standard EKFs (Huang, Mourikis and Roumeliotis, ISER 2010), while the
complementary estimator integrates the gyro and holds 0.12°. Instantaneous IMU samples
held over each 5 ms interval (as Gazebo delivers them) leave noise-free
dead reckoning about 0.3° off on `tumbling` and `aggressive`, a real
sampling (coning) error a filter must tolerate. A flipped yaw-rate sign fails every turning scenario. Swapped
accelerometer x/y axes fail `tumbling` and `car_circle` but not the flown
ones, where (without drag) a multirotor's accelerometer reads almost
nothing on x and y; the straight-line scenarios detect neither. The data are idealized (no latency,
vibration, banking, or wind), so the suite catches frame, sign, timing,
and sensor-fusion mistakes, not tuning.

## Sensor bus and delivery timing (`sensor_timing`)

`sensors/bus/__init__.py` turns each processed measurement into an immutable
`Sample` on `sensors/<kind>`:

| Stream | Payload | Frame ID |
| --- | --- | --- |
| `imu` | `ImuReading` (specific force, angular rate) | `drone/imu` |
| `gps` | `GpsReading` (lat, lon, alt, ENU velocity, optional `GpsStatus`) | `wgs84` |
| `gps_heading` | `GpsHeadingReading` | `drone/gps_heading` |
| `baro` | `BaroReading` (pressure, ISA altitude) | `drone/baro` |
| `magnetometer` | `MagnetometerReading` (µT) | `drone/magnetometer` |
| `rangefinder` | `RangeReading` (NaN when out of range) | `drone/rangefinder` |
| `optical_flow` | `OpticalFlowReading` | `drone/optical_flow` |
| `battery_monitor` | `BatteryReading` | `drone/battery` |
| `esc` | `EscTelemetry` (rotor speeds) | `drone/esc` |
| `lidar` | `LidarPoints` (body-axis points, reflectivity) | `drone/body` |
| `camera` | `CameraFrame` (RGB) | `drone/camera` |
| `wheel_encoders` | `EncoderReading` (wheeled robots: counts, wheel speeds, steering angles) | `vehicle/wheels` |
| `joint_encoders` | `JointStateReading` (MuJoCo bipeds: counts, joint angles and velocities; [9 Bipeds](9_bipeds.md)) | `biped/joints` |

Measurements enter after the error and fault models; a dropped GPS fix never
enters. The bus is created when an estimator is configured.

Per stream, `sensor_timing.<kind>` has:

| Key | Default | Meaning |
| --- | --- | --- |
| `timestamp_offset_s` | 0 | Sensor clock error: `sim_time_ns` = measurement time + offset |
| `latency_s` | 0 | Delivery delay after measurement |
| `jitter_s` | 0 | Extra half-normal delay, std of the underlying normal |

Two more keys sit on `sensor_timing` itself: `seed` and `reorder_window_s`
(default 0.004 s). A stream stays first-in first-out. Different latencies
make streams arrive out of order relative to each other; `late_samples` in
`summary.json.sensor_bus` counts them. Gazebo delivers topics on separate
transport threads, so the window holds samples briefly and releases them by
delivery time, then timestamp, then a fixed priority (IMU first). The window
delays delivery only, never timestamps. Camera frames carry their capture
time and arrive after `sensors.camera.latency_s`.

## Reference missions (`mission`)

`control/references.py` gives analytic position, velocity, acceleration,
yaw, and yaw rate. The built-in controller uses the acceleration as
feed-forward: `a = Kp(p_ref − p) + Kv(v_ref − v) + a_ref`, clipped as
before. Missions need rotor-thrust mode without keyboard. Mission time
starts at the first state, or once take-off completes after a ground start.

| Type | Keys used |
| --- | --- |
| `hold` | `center_m`, `yaw_deg` |
| `step` | `center_m`, `step_m`, `step_time_s` |
| `waypoints` | `waypoints_m`, `speed_mps`, `dwell_s`, `laps`, `yaw_mode` (`fixed`/`path`), `yaw_rate_dps` |
| `circle` | `center_m`, `radius_m`, `speed_mps`, `yaw_mode` |
| `figure_eight` | `center_m`, `radius_m` (half-width), `speed_mps` (peak) |
| `chirp` | `center_m`, `axis`, `amplitude_m`, `frequency_start_hz`, `frequency_end_hz`, `duration_s` |
| `doublet` | `center_m`, `axis`, `amplitude_m`, `pulse_s`, `step_time_s` |

How each type behaves:
- **Waypoints** fly stop-and-go minimum-jerk segments from the mission
  start position. Each segment lasts `1.875·d / speed_mps`, so the peak
  speed equals `speed_mps`. In `path` yaw mode the vehicle first turns to
  face each segment.
- **Steps and doublets** are discontinuous on purpose, to measure step
  responses.
- **Chirps** sweep frequency linearly, for closed-loop frequency-response
  and system-identification runs.
- **When a mission ends**, the vehicle holds the final reference.

Example layers are in `configs/missions/`: `step_x`, `square` (two laps in
the training scene), `circle`, `figure_eight`, `chirp_x`, `doublet_z`, and
`circuit_lap` (for `worlds/circuit.json`; the lap takes 107 s and was flown in lockstep without contacts, 0.31 m tracking RMSE).

## Metrics (`metrics.json`)

Every run writes `metrics.json`, also copied to `summary.json.metrics`.

**Estimation** (`evaluation/estimation.py`). Truth is interpolated to each
estimate's timestamp (linear for position and velocity, slerp for attitude)
before comparing:
- **Errors:** RMSE, mean, 95th percentile, maximum, and final value of the
  position (also horizontal and vertical), velocity, attitude, and yaw
  errors, plus bias errors against the effective bias of the IMU readings
  the estimator receives (`evaluation/imu_bias.py`). That bias is the
  delivered reading minus the error-free Gazebo reading, in body axes, so
  raw or calibrated depending on the active calibration, averaged over
  1 s. It covers every error source that does not average out (offsets,
  drift, temperature, scale and mount errors at the current motion), and it
  stays correct whether or not a calibration is applied.
- **NEES consistency:** NEES = eᵀP⁻¹e over the states the estimate holds
  (15 for the full state; see partial estimates above), with mean and
  fraction inside the two-sided 95 % χ² interval. A consistent filter has a
  mean equal to the degrees of freedom and about 95 % inside.
- **Drift** (`evaluation/trajectory.py`, under `trajectory`): absolute
  trajectory error after no alignment (`ate.none`) and after the best
  yaw-and-translation alignment (`ate.yaw`, the standard for visual- or
  lidar-inertial odometry, whose global position and yaw are
  unobservable), each with position and, given attitudes, rotation
  statistics and the fitted transform; and relative pose error over 1 s,
  10 s, 1 m, and 10 m of true travel (`rpe.1s` … `rpe.10m`): translation
  and rotation error of the relative motion, in the start pose's body
  frame, plus drift in percent of the distance for the metre segments
  (Sturm et al. 2012; Zhang & Scaramuzza 2018). RPE needs attitudes;
  segments longer than the run have `count` 0. `align()` also offers
  `se3` and `sim3` (Umeyama) for offline analysis.
- **NIS:** the same statistics for each estimator-reported innovation
  (GPS for the built-in EKF).

**Control** (`evaluation/control.py`):
- **Tracking error** against the reference at the same time: position,
  horizontal, vertical, velocity, and yaw. The reference is the mission's,
  or the controller's own `tracking_reference` when it defines one
  (`control.tracking_reference` says which).
- **Maximum tilt.**
- **Effort:** mean thrust-to-weight, RMS thrust deviation from weight, and
  mean rotor-thrust slew in N/s.
- **Saturated fraction** of commands.
- **Step response** for `step` and `doublet` missions: 10–90 % rise time,
  overshoot, settling time (to within the larger of 2 % and 0.05 m), and
  steady-state error over the last 20 % of the window.

Rerun shows the per-sample errors under `evaluation/estimation` and
`evaluation/tracking`.

Verified in lockstep on the training square (two laps at 1.5 m/s, built-in
controller and EKF, ideal sensors): tracking RMSE was 0.102 m flying on
truth and 0.103 m flying on the estimate, with 4 mm estimation RMSE.

With `configs/sensors/sensor_errors.json` the estimate drifts. That layer
has a 1 m horizontal and 2 m vertical GPS error correlated over 60 s, while
the EKF assumes white GPS noise. Results:
- **Estimation:** 2.0 m position RMSE and NEES 147, an inconsistent filter.
- **Control:** flying on the estimate gave 2.1 m true tracking error, and
  the vehicle touched the ground at 2 s while following a high altitude
  estimate.

That is the estimator's limitation, which this harness is meant to expose.

## Run health verdict (`health`)

Every run also gets a truth-based health verdict in `summary.json.health`
(`evaluation/health.py`), printed at the end of the run. It answers "did
the simulated flight go physically wrong?", so that a crash is never read
as a slightly worse metric. Like the metrics it is evaluation only and
never affects the flight.

`verdict` is `failed` if any finding failed, `warning` if any warned, else
`ok`. Each entry in `findings` has `kind`, `severity`, `time_s` (first
occurrence, seconds since the first odometry sample; null for run-level
findings), `count` (occurrences, e.g. contact samples), `value` (the worst
value seen), `subject` (e.g. the obstacle's model), and a `message`.

| Kind | Severity | Condition |
| --- | --- | --- |
| `non_finite` | failed | NaN or infinity in truth, a thrust command, or an estimate |
| `flipped` | failed | tilt above `flip_tilt_deg` for at least `flip_duration_s` |
| `hard_impact` | failed | a contact while the true speed in the preceding `impact_window_s` exceeded `hard_impact_speed_mps` |
| `obstacle_contact` | failed | contact with any model other than `ground` or `terrain` (the attached payload is ignored) |
| `below_ground` | failed | body centre more than `below_ground_margin_m` below the ground or terrain surface |
| `no_liftoff` | failed | commanded thrust ≥ `no_liftoff_thrust_ratio` × weight for `no_liftoff_s` while the vehicle neither rose 5 cm nor moved faster than 0.2 m/s (commands not reaching the motors, a pinned vehicle) |
| `incomplete` | failed | the run ended on an error before its duration (e.g. a stale estimate) |
| `interrupted` | warning | Ctrl-C or SIGTERM (closing the keyboard window is a normal end) |
| `ground_contact` | warning | a touchdown after at least `touchdown_gap_s` without contact; resting on the ground from the start is not one |
| `tracking_lost` | warning | tracking position error (mission or controller reference, see Metrics) above `tracking_lost_m` for `tracking_lost_s`; a warning on purpose, so poor tracking stays in batch aggregates as a result |
| `left_ground_area` | warning | flew past the ground plane's edge (also `left_ground_area_s`) |
| `saturated` | warning | more than `saturated_fraction` of non-warm-up commands saturated |
| `dropped_messages` | warning | more than `max_dropped_messages` messages dropped (ingress queues plus command events) |
| `ordering_timeouts` | warning | lockstep periods processed before every scheduled sample arrived (not deterministic; [2 Simulation](2_simulation.md#lockstep-simulation)) |

The thresholds are the drone config's `health` section, recorded in the
verdict:

| Key | Default | Units |
| --- | --- | --- |
| `flip_tilt_deg` | 90 | deg, in (0, 180] |
| `flip_duration_s` | 0.5 | s |
| `hard_impact_speed_mps` | 2.0 | m/s |
| `impact_window_s` | 0.1 | s |
| `below_ground_margin_m` | 0.1 | m |
| `touchdown_gap_s` | 0.5 | s |
| `saturated_fraction` | 0.5 | fraction, in (0, 1] |
| `max_dropped_messages` | 0 | count |
| `no_liftoff_s` | 1.0 | s |
| `no_liftoff_thrust_ratio` | 1.2 | × true weight, > 1 |
| `tracking_lost_m` | 2.0 | m |
| `tracking_lost_s` | 3.0 | s |

Contacts come from the drone body's contact sensor, so they cover the
body box only. The impact speed looks back over a window because Gazebo can
deliver a contact after the post-impact odometry. A deliberate landing
gives a `ground_contact` warning; aerobatic experiments should raise
`flip_tilt_deg` or `flip_duration_s`.

Verified in lockstep: a hover was `ok`; with the battery started at 1 %
charge from 2 m, the vehicle fell and the run `failed` with a 6.0 m/s
ground impact at 3.5 s.

## Offline replay

Estimators can be developed and compared without Gazebo. A run with
`algorithms.record_bus` set to `light` (`configs/algorithms/record_replay.json`)
or `all` writes `replay.jsonl` (`experiments/harness/replay_log.py`):

- a header with the resolved settings, the true weight, and the
  `AlgorithmContext` the plug-ins were given;
- every sample the sensor bus delivered, in delivery order, interleaved
  with the truth samples (and the effective IMU bias the metrics score
  against) exactly as the live run processed them.

Recording creates the sensor bus even without an estimator, so a flight
can be recorded once and used for any number of estimators. `light` keeps
logs small (about 190 kB per simulated second with IMU at 200 Hz and GPS at
10 Hz); `all` adds camera frames and lidar points.

```bash
robotlab ... --drone configs/algorithms/record_replay.json --output outputs/rec
robotlab-replay outputs/rec --output outputs/rec-ekf                      # estimator as flown
robotlab-replay outputs/rec --output outputs/rec-mine --estimator mypkg.filters:MyFilter \
  --set 'algorithms.estimator_options={"gain": 2}'
robotlab-replay outputs/rec --output outputs/rec-tuned --set 'ekf.gps_std_m=[1,1,2]'
```

Repeat `--estimator` to compare several on the same recording: each
replays into `<output>/<class name>`, and `comparison.md` lists their
estimation errors, yaw-aligned ATE, 10 m drift, and 10 s relative
rotation error (lowest marked), and NEES. `--set` applies to all of
them, so give estimator-specific options only when comparing one at a
time.

`robotlab-replay` (`experiments/harness/replay.py`) builds the estimator from the
recorded settings plus `--set` overrides (dotted keys, JSON values,
validated like any config layer) and the recorded context, feeds it the
samples in order, and scores it against the recorded truth with the same
metrics as a live run. It writes `estimates.jsonl`, `metrics.json`
(`estimation` section), `algorithm-debug.jsonl`, `replay-settings.json`,
and `replay-summary.json` into a fresh directory. The estimator never sees
truth.

Replay is **open loop**: the recorded flight does not change, so it suits
estimators, not controllers, and flying on a different estimate still
needs the simulator. The context is as recorded (sensor overrides do not
change it). Recordings made before 2026-10-25 carry three removed
`ekf` keys (`reorder_capacity`, `max_sensor_lag_sim_s`,
`sensor_watchdog_wall_s`); replay drops them and lists them in
`replay-summary.json.migrated_settings`. Verified in lockstep: replaying the built-in EKF on a 20 s
square with sensor errors reproduced the live `estimates.jsonl`,
`algorithm-debug.jsonl`, and estimation metrics exactly, in 3.4 s.

## Batch experiments and baselines

```bash
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch --dry-run
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch --save-baseline
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch-2 --check   # exit 1 on regression or failed run
```

An experiment file (`experiments/harness/batch.py` documents every key) names:
- the scene, `drone` layers, control mode, and duration (or `robot`:
  `rover`, `car`, or `tractor` for wheeled robots, without a control mode;
  see [8 Ground vehicles](8_ground_vehicles.md#routes-randomization-and-batch-runs)),
- `seeds`, and `parameters` (dotted config keys with lists of values),
- fixed `set` overrides,
- `"recording": false` to skip each run's `flight.rrd` (faster, same metrics),
- the `metrics` to collect (dotted paths into `metrics.json`, or
  `summary.<path>`; default: tracking RMSE and maximum, mean
  thrust-to-weight, estimation position and attitude RMSE, NEES,
  yaw-aligned ATE, 10 m drift, and completion),
- the `baseline` file and `tolerances`.

How runs are built and executed:
- Runs are every parameter combination times every seed.
- Each run's overrides become an extra config layer, so they are validated
  like any configuration.
- A seed sets every `seed`/`random_seed` in the resolved configuration to
  seed + CRC32(key path), so the random streams stay independent and adding
  new seed keys never changes existing ones (stable baselines).
- Runs are separate `robotlab` processes, `parallel` at a time, each with a
  fresh output directory (non-empty ones are refused) and a private Gazebo
  transport partition and discovery ports. Example on 8 cores: twelve 40 s
  flights take 144 s one at a time, 72 s with 3 at once, and 54 s with 6;
  more than 6 gains little.
- Ctrl-C or SIGTERM stops the batch: no further runs start, running ones are
  sent SIGTERM and save their results (marked `interrupted`), any still
  running after 60 s are killed, and `robotlab-batch` exits with 130
  (Ctrl-C) or 143 (SIGTERM) without aggregating. Children also stop if the
  batch itself is killed (see [2 Simulation](2_simulation.md#stopping-and-cleanup)).

`comparison.md` (also printed) puts the groups side by side, one row per
metric with `mean ± std (n)`, marking the best group where the metric's
tolerance `direction` is `increase` (lowest best) or `decrease` (highest
best; ties are not marked), and listing excluded runs. Sweeping
`algorithms.estimator` or `algorithms.controller` as a parameter therefore
compares algorithms: `configs/experiments/controllers_square.json` flies
the built-in and example controllers on three randomized vehicles each
(52 s wall). Result: tracking RMSE 0.67 ± 0.08 m (built-in) against
1.30 ± 0.20 m (example), peak tilt 8.6° against 9.7°, while the example
commands smoother thrust (rotor slew 0.56 against 0.87 N/s).

`batch-results.json` holds every run, with its health verdict and
findings, and, per parameter group, the count, mean, standard deviation,
minimum, maximum, and values of each metric.

Runs whose health verdict is `failed` are left out of the aggregates and
listed in their group's `excluded_runs`: a crashed run's numbers describe
the crash, not the algorithm. Warnings are kept. Runs from before the
verdict existed have none and are included.

A baseline stores the group means. `--check` flags any metric whose mean
moved more than `absolute + relative·|baseline|`. The `direction` can be
`both` (default; deliberate improvements then need a new baseline),
`increase` (higher is worse), or `decrease`. Missing metrics count as
regressions, and `--check` also fails when any run's health verdict is
`failed` (listed as `health_failed_runs`).

Verified with `step_wind_seeds` (2 wind conditions × 3 seeds, 3 in parallel,
21 s wall time):
- **Repeatability:** a repeated batch passed the check exactly, since
  lockstep is deterministic.
- **Detection:** assuming 3× the GPS noise in the EKF failed the check on
  position error, attitude error, NEES, and NIS (exit code 1).

The same batch shows that a steady 3 m/s wind leaves the built-in
controller (no integral action) a 0.58 m steady-state error.
