# 7. Experiments: plug-ins, missions, and scores

This guide is about testing your own algorithms:

1. [how to plug them in](#algorithm-plug-ins-algorithms);
2. [what the drone flies](#reference-missions-mission);
3. [how they are scored](#metrics-metricsjson), and [whether the run went
   well](#run-health-verdict-health);
4. [how to replay a recording](#offline-replay), and
   [how to compare many runs](#batch-experiments-and-baselines).

```text
Gazebo sensors → errors and faults → sensor bus → estimator ─┐
                                     (delays)                 │ estimate
Gazebo true state ─┬───────────────────────→ control state → controller → motors
                   │                   (truth or estimate)       ↑
                   └→ scores (metrics.json)                  mission
```

The truth is used only for three things: to make sensor readings, to move the
simulated robot, and to calculate scores. A controller gets it only if
`control_state_source` is `truth`. An estimator never gets it.

## Algorithm plug-ins (`algorithms`)

Your algorithm is a class. You select it in a settings file:

```json
{"algorithms": {"estimator": "mypkg.filters:MyEstimator",
                "estimator_options": {"gain": 2.0}}}
```

RobotLab then creates `MyEstimator(context, options)`. Check your options yourself,
because RobotLab passes them on as they are.

**For most filters you need less than this**: see
[5 Estimation](5_estimation.md#writing-your-own-filter). The rest of this section is
for complete plug-ins.

| Key | Default | Meaning |
| --- | --- | --- |
| `estimator` | "" | "" (none), `gps_imu_ekf` or `filter` (built-in), or `package.module:Class` |
| `estimator_options` | {} | Passed to the estimator; built-in default: the `ekf` section |
| `controller` | "" | "" or `manual` (built-in), `cascaded` ([replace one part](4_control.md#replacing-only-one-part)), or `package.module:Class` |
| `controller_options` | {} | Passed to the controller; built-in default: the `controller` section |
| `control_state_source` | truth | `truth` or `estimate` (needs an estimator) |
| `control_estimate_parts` | all four | Which of `position`, `velocity`, `attitude`, `body_rates` come from the estimate; the others stay true ([5 Estimation](5_estimation.md#flying-on-the-estimate)) |
| `sensor_filters` | none | Smoothing of readings for the `estimator` and for `control` ([5 Estimation](5_estimation.md#smoothing-sensor-readings)) |
| `max_estimate_age_s` | 0.1 | Older estimate at a control tick stops the mission (`StaleEstimate`) |
| `evaluation_rate_hz` | 50 | Rate at which estimates are scored |
| `evaluation_start_s` | 2 | Estimates in the first seconds are not scored (convergence) |
| `record_bus` | off | Record bus deliveries and truth for offline replay: `off`, `light` (all streams but camera and lidar), `all` ([Offline replay](#offline-replay)) |
| `observers` | [] | Extra estimators run beside `estimator`, scored but never driving control: `{"name", "estimator", "estimator_options", "sensor_filters"}` each ([Observer estimators](#observer-estimators)) |

### What your class is told (`context`)

`context` holds what an engineer would know before the flight:

| Attribute | Contents |
| --- | --- |
| `gps_reference` | The GPS position of the world's origin |
| `vehicle` | Mass, size, rotors: as designed. With randomization the simulated drone differs, and you are not told |
| `wheeled`, `track` | The same for wheeled robots, and the race track or route |
| `course` | The gates of a [drone race](2_simulation.md#drone-race), in flying order |
| `sensors` | For every sensor that is on: its frame, rate, and where it is mounted |
| `log(...)` | Records your own values (below) |

**Cameras** also have `context.sensors["camera"].camera`: image size, focal length and
centre in pixels, and lens distortion, in OpenCV's format. The values are exact.

- A camera's own axes are x forward, y left, z up. Image algorithms use the *optical*
  frame: z forward, x right, y down.
- `extrinsics(source, target)` gives the rotation and offset between two sensors. Add
  `source_optical=True` for a camera's optical frame.
- For wide lenses, the focal length holds only near the image centre.

### Recording your own values

```python
context.log("my_filter/innovation", sample.sim_time_ns, [dx, dy], ["x", "y"])
```

They appear in Rerun under `algorithms/my_filter/innovation` and in
`algorithm-debug.jsonl`. Values must be finite. Use the time of the sensor reading, not
the clock on the wall.

### Estimators

```python
class MyEstimator:
    inputs = ("imu", "gps", "baro")              # streams to receive

    def __init__(self, context, options): ...
    def on_sample(self, kind, sample): ...        # one bus Sample, in delivery order
    def latest(self): ...                         # Sample[EstimatedState] or None
    def drain_innovations(self): return []        # Innovation(name, nis, dof, accepted)
    def summary(self): return {}
```

- `on_sample` is called for each reading, one at a time. One sensor's readings are always
  in order. Different sensors may be out of order if their delays differ.
- **You don't have to estimate everything.** Leave out what you don't know:
  `EstimatedState(quaternion_xyzw=q)` is fine for an attitude filter. You need at least
  a position or an attitude.
- The covariance is optional. It covers only the parts you give, with 3 rows each, in the
  order position, velocity, attitude, accelerometer bias, gyro bias.
- Scores skip what is missing. To fly on your estimate, you need position, velocity, and
  attitude.

The exact rules are in `estimation/interface.py`.

### Controllers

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

- `state` has position, velocity, attitude, turn rate, and `source` (`truth` or
  `estimate`). In a race, `state.opponents` has the other drones' true states.
- `request` is what to do: a `FlightCommand` (keyboard, take-off, or failsafe) or a
  `ReferencePoint` (mission).
- `update_attitude` returns one thrust per rotor (N).
- Set `saturated` when you ask for more than the rotors can give.

Optional:

| Method | Use |
| --- | --- |
| `surface_commands()` | For wings: aileron, elevator, and rudder angles (rad) |
| `tracking_reference(position, velocity, attitude)` | If you fly your own route: where you want to be now. The score then uses this instead of the mission |

The exact rules are in `control/interface.py`.

### Flying on the estimate

With `control_state_source: "estimate"`, the controller gets the newest estimate, or only
the parts in `control_estimate_parts`. The
turn rate comes from the gyro, minus the estimated bias.

- Before the first estimate, the controller waits.
- If the estimate becomes older than `max_estimate_age_s`, the run stops.

`configs/algorithms/ekf_in_the_loop.json` does this with the built-in EKF.

### Observer estimators

Compare several estimators **in the same flight**. They all get the same readings. Only
the main one can steer the drone.

```json
{"algorithms": {"estimator": "gps_imu_ekf",
                "observers": [{"name": "mine", "estimator": "mypkg.filters:MyEstimator"}]}}
```

`name` may have letters, digits, `_`, and `-`, but not `primary`. `estimator` may be
`""` to run only observers.

| Result | Contents |
| --- | --- |
| `comparison.md` | All estimators side by side, best in bold |
| `observers/<name>/estimates.jsonl` | Its estimates |
| `metrics.json`, `observers.<name>` | Its scores |
| `summary.json`, `algorithms.observers.<name>` | Its own summary |

**Example:** `configs/algorithms/ekf_with_observers.json` runs the EKF and two example
filters. On a 12 s square with sensor errors the position errors were 1.56 m (EKF),
2.18 m (IMU example), and 1.62 m (complementary).

Rerun and the health check show only the main estimator.

### Writing a plug-in: examples and the contract test kit

| Example | Select with | What it does |
| --- | --- | --- |
| `estimation/examples/complementary_estimator.py` | `robotlab.estimation.examples.complementary_estimator:ComplementaryEstimator` | A complete estimator. The gyro gives the attitude, gently corrected by gravity; the GPS corrects position and velocity |
| `estimation/examples/imu_gps_filter.py`, `wheel_odometry_filter.py` | `filter` ([how](5_estimation.md#selecting-your-filter)) | Filters: only the maths |
| `control/examples/cascaded_pd_rotor_controller.py` | `robotlab.control.examples.cascaded_pd_rotor_controller:CascadedPdRotorController` | A complete drone controller: position → tilt → turning force → rotors. It follows a square to 0.148 m (built-in: 0.101 m) |

Cars and two-legged robots have their own rules and examples
([8 Ground vehicles](8_ground_vehicles.md#controllers), [9 Bipeds](9_bipeds.md#controllers)).

**Check your class in a unit test**, without a simulator:

```python
from robotlab.testing.plugins import check_controller, check_estimator

def test_my_filter():
    report = check_estimator(MyFilter, {"gain": 2.0})
    assert report.final_position_error_m < 0.5

def test_my_controller():
    check_controller(MyController, {})
```

| Function | It checks |
| --- | --- |
| `check_estimator` | On a simulated hover: estimates are finite, never from the future, and never go back in time; the covariance is valid; a second run gives the same result |
| `check_controller` | On a hover: one valid thrust per rotor, together within 10 % of the weight; a second run gives the same result |

A broken rule raises `PluginContractError` with the reason. Passing means that your class
*fits*, not that it is *good*.

### Estimator scenario suite

Nine short, made-up motions that each test one weakness of an estimator. No Gazebo, and
exactly repeatable:

```bash
robotlab-eval-estimators --list                       # candidates and scenarios
robotlab-eval-estimators --output outputs/bench       # all candidates, all scenarios
robotlab-eval-estimators --output outputs/bench-mine --candidates mypkg.bench:CANDIDATES \
  --candidate gps_imu_ekf --candidate my_ekf --scenario circle --check
```

The results are `benchmark.md` (tables, best in bold) and `benchmark.json`. All built-in
estimators on all scenarios take about a minute.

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

Each cell of the table says `pass`, `fail` (a limit was exceeded), `unchecked` (no limit
set), `skipped` (this vehicle lacks a sensor), or `error`. `--check` exits with 1 on a `fail`
or `error`.

**Add your own filter:** make a `dict[str, Candidate]` in your package and pass it with
`--candidates mypkg.bench:CANDIDATES`. A `Candidate` holds the class, its options, its
sensors, and optional limits. `robotlab/testing/candidates.py` has the built-in ones as
examples. Add yours there to make it a permanent unit test.

**In Python:**

```python
report = run_scenario(MyFilter, options, SCENARIOS["circle"],
                      sensors=("imu", "gps", "magnetometer", "baro"))
assert not report.violations({"position_rmse_m": 0.1})
```

The report has the errors, and the mean NIS per measured number (about 1 is good). Leave the
first seconds out with `settle_s` (2 s; 10 s for `biased_imu`).

**Results of the built-in estimators** (IMU and GPS):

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

Some errors are nobody's fault:

- **Heading while hovering** can't be seen with GPS and IMU alone.
- **A tilt of 1° looks exactly like an accelerometer error** of 0.18 m/s² in a hover.
- **The complementary filter** assumes that the accelerometer shows only gravity. In a curve
  that is wrong, so its tilt is off.
- **`tumbling`:** the drone turns on the spot, so the EKF can't see its heading (11.5° off),
  but believes it can. That is a known weakness of standard EKFs (Huang, Mourikis &
  Roumeliotis 2010).
- **Gaps between IMU readings** cost about 0.3° in fast motions, even without noise.

What the suite finds: wrong signs, swapped axes, wrong frames, and timing mistakes. **What it
doesn't:** good tuning, because there is no delay, vibration, or wind.

**Where the sensor data comes from.** The paths are ones that a real drone could fly: it banks
into curves. The same sensor models are used as in Gazebo where possible:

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

Adding a sensor never changes the data of the others. The camera is slow (36 ms per
picture), so use it only when needed.

## Sensor bus and delivery timing (`sensor_timing`)

The sensor bus brings the readings to your estimator, with the delays of a real robot. A
reading arrives as a `Sample`: a number, a time, a frame, and the `payload` with the values:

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

Errors and faults are already in the readings. A lost GPS fix never arrives.

For each sensor you can set, in `sensor_timing.<sensor>`:

| Key | Default | Meaning |
| --- | --- | --- |
| `timestamp_offset_s` | 0 | Sensor clock error: `sim_time_ns` = measurement time + offset |
| `latency_s` | 0 | Delivery delay after measurement |
| `jitter_s` | 0 | Extra half-normal delay, std of the underlying normal |

**Example:** `{"sensor_timing": {"gps": {"latency_s": 0.1}}}` delivers every GPS fix 0.1 s
late. It still has the time at which it was measured, so your filter can tell.

- With different delays, readings of different sensors arrive out of order. `late_samples` in
  `summary.json.sensor_bus` counts them.
- `seed` sets the random part of the delay.
- `reorder_window_s` (0) makes *every* reading wait this long, to sort readings that arrive
  almost together. You rarely need it: the `filter` estimator
  [sorts late readings itself](5_estimation.md#late-readings).
  *Migration (2026-12-24):* the default was 0.004 s, a hidden delay of at least 4 ms. Set 0.004 to
  get it back.
- `configs/scenarios/realistic_delays.json` has plausible delays for every part of a drone
  ([how old is the data?](4_control.md#how-old-is-the-data)).
- Camera pictures have the time of the picture, and arrive after `sensors.camera.latency_s`.

## Reference missions (`mission`)

A mission tells the controller where to be at every moment. It needs rotor-thrust mode
without the keyboard. It starts with the flight, or after the automatic take-off.

A mission also gives the speed and acceleration, and the built-in controller uses them to
react early.

| Type | Keys used |
| --- | --- |
| `hold` | `center_m`, `yaw_deg` |
| `step` | `center_m`, `step_m`, `step_time_s` |
| `waypoints` | `waypoints_m`, `speed_mps`, `dwell_s`, `laps`, `yaw_mode` (`fixed`/`path`), `yaw_rate_dps` |
| `circle` | `center_m`, `radius_m`, `speed_mps`, `yaw_mode` |
| `figure_eight` | `center_m`, `radius_m` (half-width), `speed_mps` (peak) |
| `chirp` | `center_m`, `axis`, `amplitude_m`, `frequency_start_hz`, `frequency_end_hz`, `duration_s` |
| `doublet` | `center_m`, `axis`, `amplitude_m`, `pulse_s`, `step_time_s` |

- **Waypoints:** fly to a point, stop, and go on. `speed_mps` is the highest speed. With
  `yaw_mode: "path"` the drone first turns towards the next point.
- **Step and doublet** jump suddenly, to test how the controller reacts.
- **Chirp** swings back and forth faster and faster, to find which speeds the controller
  can follow.
- At the end the drone holds its last position.

Ready-made missions are in `configs/missions/`: `step_x`, `square`, `circle`,
`figure_eight`, `chirp_x`, `doublet_z`, and `circuit_lap`. The last is for
`worlds/circuit.json` and takes 107 s.

## Metrics (`metrics.json`)

Every run is scored against the truth. Start with these:

| Question | Look at | Good is |
| --- | --- | --- |
| How far off is my estimate? | `estimation.errors.position_m.rmse` | low |
| Is my filter honest about its accuracy? | `estimation.nees` | close to the number of states |
| How well did the drone follow the path? | `control.tracking.position_m.rmse` | low |

**RMSE** is the typical error, in which large errors count more. Each error also has the
mean, the 95th percentile (`p95`: 95 % of the errors are smaller), the maximum, and the
final value. The first 2 s are not scored (`evaluation_start_s`).

### Estimation

- **Errors:** position (also horizontal and vertical), velocity, attitude, heading, and
  bias. Biases are compared with the true error of the readings that the estimator really
  got, so also after calibration.
- **NEES:** is the filter as sure as it should be? It compares the real error with the
  covariance. For a filter with 15 values, an honest result is about 15.
  **Much higher means too sure of itself**, much lower means too careful.
- **NIS:** the same question for each measurement. Per measured number, about 1 is good.
  A GPS position has 3 numbers, so about 3.
- **ATE** (`trajectory.ate`): the error of the whole path. `yaw` first shifts and turns the
  path to fit best. Use that for camera or lidar odometry, which can't know the absolute
  position.
- **RPE** (`trajectory.rpe`): the drift over 1 s, 10 s, 1 m, and 10 m. It needs an attitude.

### Control

- **Tracking error:** the distance to the reference. `control.tracking_reference` tells
  whether that was the mission or the controller's own route.
- **Maximum tilt** and **effort:** thrust compared with the weight, and how quickly the
  rotor thrusts change (N/s). Low is smooth.
- **Saturated fraction:** how often the controller asked for more than possible.
- **Step response**, for step and doublet missions: rise time, overshoot, settling time,
  and the error that remains.

**Example** (square, perfect sensors): the drone followed the path to 0.102 m on the truth,
and to 0.103 m on the EKF's estimate.

**Example** (`sensor_errors.json`): the GPS error drifts by 1 to 2 m, which the EKF does not
expect. Its error was 2.0 m, and NEES 147 instead of 15: far too sure of itself. Flying on
that estimate, the drone was 2.1 m off and touched the ground.

The code is in `evaluation/`. In Rerun the errors are under `evaluation/`.

## Comparing flights in a picture

A score says *who* is better. A graph shows *when*: does it overshoot, react late, or
shake? `robotlab-plot` draws up to three finished flights on top of each other:

```bash
robotlab-plot outputs/builtin outputs/my-controller --output outputs/compare.png
```

| Graph | Look for |
| --- | --- |
| Path from above | Cut corners. The dashed line is the wanted path |
| Position error | Peaks after a turn: overshoot, or reacting late |
| Distance from the line | Cars with a track or a route: how well they follow it |
| Speed, steering | Cars: braking too early, or a nervous steering wheel |
| Tilt | Fast up and down: the controller shakes |
| Strongest rotor | How close the motors come to their limit (the grey line) |
| Estimate error | How wrong the estimator was, if there was one |

It also prints the typical (root mean square) and the largest value of each.

- `--from 5 --to 10` shows only that part of the flight (simulation time, in seconds).
  Use it when the start of a flight makes the rest look flat.
- The file ending chooses the format: `.png`, `.svg`, or `.pdf`. An existing picture is
  overwritten; without `--output` it is `outputs/plot.png`.
- A graph without data is left out. Position error and rotor thrust are for
  drones. Two-legged robots show their path, speed, and tilt.
- Fly the same mission in [lockstep](2_simulation.md#lockstep-simulation), or you compare
  luck.
- For one flight in detail use Rerun. For more than three, use
  [batch experiments](#batch-experiments-and-baselines).

## Run health verdict (`health`)

Did the robot crash, flip, or get lost? Every run ends with a verdict: `ok`, `warning`, or
`failed`. It is printed, and saved in `summary.json` under `health`. A crash is then never
mistaken for just a bad score. The verdict never influences the flight.

`findings` lists the reasons, each with the time, how often it happened, and the worst
value.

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
| `vehicle_contact` | warning | touched an opponent in a race |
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

- Only the body box can touch something, not the propellers.
- A normal landing gives a `ground_contact` warning.
- For aerobatics, raise `flip_tilt_deg` or `flip_duration_s`.

## Offline replay

For drones and wheeled robots.

Record one flight, and run your estimator on it as often as you like, without Gazebo. A
30 s flight takes about 2 s. The [tutorial](10_first_filter.md) shows it step by step.

```bash
robotlab ... --drone configs/algorithms/record_replay.json --output outputs/rec
robotlab-replay outputs/rec --output outputs/rec-1                          # estimator as flown
robotlab-replay outputs/rec --output outputs/rec-2 --estimator mypkg.filters:MyEstimator \
  --set 'algorithms.estimator_options={"gain": 2}'
robotlab-replay outputs/rec --output outputs/rec-3 --set 'ekf.gps_std_m=[1,1,2]'
```

- `--set` changes one setting. The value is JSON.
- Repeat `--estimator` to compare several; `comparison.md` shows them side by side. `--set`
  applies to all of them, so use one at a time if they need different options.
- `record_bus: "light"` records everything except camera and lidar (190 kB per second);
  `"all"` includes them.

Your estimator gets exactly the same readings, in the same order, as in the flight.
Replaying the EKF gives the same estimates as live, digit for digit.

**Replay can't test controllers**, because the recorded flight does not change.
Changing sensor settings has no effect either: the readings are already recorded.

Results: `metrics.json`, `estimates.jsonl`, `algorithm-debug.jsonl`,
`replay-settings.json`, and `replay-summary.json`. Recordings from before 2026-10-25 still
work; settings that no longer exist are left out and listed in `migrated_settings`.

### Export for visual odometry (EuRoC)

`robotlab-export-euroc` writes a recorded flight with camera images as a **EuRoC**
sequence: the folder layout of ETH's EuRoC drone datasets. Visual and visual-inertial
odometry tools read it, for example FusionLab (`fusionlab import-euroc`), VINS-Fusion,
and ORB-SLAM3. You get the images, the IMU readings, and the exact truth to score
against.

```bash
robotlab --headless --render-sensors --control-mode rotor-thrust \
  --scene worlds/textured_yard.json --drone configs/missions/square.json \
  --drone configs/algorithms/record_all.json --duration 20 --output outputs/vo-rec
robotlab-export-euroc outputs/vo-rec --output outputs/vo-euroc
```

| File | Contents |
| --- | --- |
| `mav0/cam0/data.csv`, `data/<time>.png` | The camera images, RGB, with every effect you configured (noise, distortion, blur, rolling shutter) |
| `mav0/cam0/sensor.yaml` | Image size, focal length, centre, distortion (k1, k2, p1, p2), and the camera's pose relative to the IMU (`T_BS`). Exact values |
| `mav0/imu0/data.csv`, `sensor.yaml` | The raw IMU readings (rad/s, m/s²), and the noise values of `sensors.imu.error_model` |
| `mav0/state_groundtruth_estimate0/data.csv` | The true IMU pose, velocity, and the IMU biases |
| `mav0/robotlab.json` | Where it came from, and what EuRoC has no place for: camera latency, exposure, rolling shutter |

Good to know:

- Record with `"record_bus": "all"` and `--render-sensors`. `light` leaves the images out,
  and the export then stops with an error.
- Pick a scene with textures, such as `worlds/textured_yard.json`. Plain-coloured walls give a
  camera nothing to follow.
- Times are simulation nanoseconds from the start of the run. A frame's time is when it was
  taken, not when it arrived.
- In EuRoC the "body" is the IMU. The export refuses an IMU away from the body's centre, a
  fisheye lens, and a nonzero `k3`, because EuRoC cannot describe them.
- The recording takes a lot of disk: about 12 MB per second of flight for the 320 × 240
  camera at 10 Hz (`replay.jsonl` keeps every pixel as text). The PNG export is much smaller.

**Result** (2026-12-25): the 20 s command above gives 201 images. FusionLab's camera-only
visual odometry followed 181 of them, in 3 pieces of 1.9 s, 4.2 s, and 11.7 s, with
position errors of 0.10 m, 0.06 m, and 0.49 m after aligning each piece to the truth.

## Batch experiments and baselines

```bash
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch --dry-run
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch --save-baseline
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch-2 --check   # exit 1 on regression or failed run
```

One flight can be luck. A batch flies many variations and gives the average and the spread.

An experiment file describes them (`experiments/harness/batch.py` explains every key):

| Key | Meaning |
| --- | --- |
| `scene`, `drone`, `duration_s` | What to fly, as on the command line |
| `control_mode`, or `robot` | For drones, or for `rover`, `car`, or `tractor` |
| `seeds` | Repeat with different random numbers. Example: `[1, 2, 3]` |
| `parameters` | Settings to vary, with a list of values each |
| `set` | Settings that are the same in all runs |
| `metrics` | Scores to collect. Example: `"control.tracking.position_m.rmse"`, or `"summary.completed"` |
| `parallel` | How many runs at once |
| `recording` | `false` writes no `flight.rrd`: 20 to 30 % faster, same scores |
| `baseline`, `tolerances` | Stored results to compare with |

Every combination of `parameters` flies with every seed. **Example:** 2 controllers × 3
seeds = 6 runs.

**To compare two controllers,** list both under `parameters`, as in
`configs/experiments/controllers_square.json`:

| | Built-in | Example |
| --- | --- | --- |
| Tracking error | **0.67 ± 0.08 m** | 1.30 ± 0.20 m |
| Largest tilt | **8.6°** | 9.7° |
| Change of rotor thrust | 0.87 N/s | **0.56 N/s** (smoother) |

**How many at once?** Twelve 40 s flights on a computer with 8 cores took 144 s one at a time,
72 s with 3, and 54 s with 6. More gains little.

Results: `comparison.md` (the table) and `batch-results.json` (every run). Runs with the
verdict `failed` are left out of the averages and listed under `excluded_runs`: their numbers
describe a crash, not your algorithm.

### Baselines

A baseline protects you from making things worse without noticing. `--save-baseline` stores the
averages. Later, `--check` compares, and exits with 1 if an average moved too far, a score is
missing, or a run failed.

"Too far" is more than `absolute + relative × |baseline|`, from `tolerances`. `direction` tells
which way is bad: `increase` (higher is worse), `decrease`, or `both` (default).

**Example:** `step_wind_seeds.json` (6 runs, about 21 s). Repeating it gives exactly the same
numbers. When the EKF was told to expect three times as much GPS noise, the check failed. It
also shows that in a steady 3 m/s wind the built-in controller stays 0.58 m off, because it has
no integral term.

### Stopping, and random numbers

- Ctrl-C stops all runs. They save their results; there is no average.
- Every run is its own program with its own folder, which must be empty.
- One seed sets all random numbers of a run, each part differently. Adding a new random model
  later does not change the existing ones.
