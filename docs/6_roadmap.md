# 6. Roadmap and proposed APIs

Everything in this document is **proposed, not implemented**, unless marked
otherwise. Code examples here do not run against the current repository.
When a part is implemented, move its description into the relevant numbered
document and update the status below.

## Status summary

| Item | Status |
| --- | --- |
| Immutable command/receipt types, exclusive thrust handle and worker | Implemented ([4 Control](4_control.md)) |
| Validated drone JSON configuration | Implemented ([3 Configuration](3_configuration.md)) |
| Layered config files (repeat `--drone`, `extends`, provenance), topic folders | Implemented ([3 Configuration](3_configuration.md#combining-files)) |
| Command-line overrides (`--set key=value`) | Future, if needed |
| `Sample`, IMU/GPS/state payloads, basic `Channel`/`Subscription`/`Publisher` | Implemented ([5 Estimation](5_estimation.md)) |
| Live EKF observer, GPS dropouts, wind, accelerometer vibration | Implemented |
| Seeded IMU Allan-variance errors and correlated GPS error | Implemented ([3 Configuration](3_configuration.md#imu-and-gps-error-models)) |
| Barometer sensor with seeded offset/drift/noise | Implemented ([3 Configuration](3_configuration.md#barometer-sensorsbaro)) |
| Barometer fusion in the EKF (altitude update plus baro-offset state) | Future, with EKF robustness work |
| Magnetometer, downward rangefinder, synthetic optical flow, multi-channel 3D lidar | Implemented ([3 Configuration](3_configuration.md#magnetometer-sensorsmagnetometer)) |
| Camera intrinsics, optical frame, and sensor extrinsics in the algorithm context | Implemented ([7 Experiments](7_experiments.md#algorithm-plug-ins-algorithms)) |
| Estimator scenario suite: every sensor stream, flown multirotor trajectories, partial estimates, ATE/RPE drift metrics | Implemented ([7 Experiments](7_experiments.md#estimator-scenario-suite)) |
| Shared filter math (state layout, measurement models, Kalman update); observer estimators beside the primary in live runs; `robotlab-eval-estimators` scenario benchmark | Implemented ([5 Estimation](5_estimation.md#shared-building-blocks), [7 Experiments](7_experiments.md#observer-estimators)) |
| Camera calibration errors (estimator-side intrinsics differing from the simulated camera) | Future |
| Procedural textures (`color`, `texture`, `ground_texture`, visual-only markings); textured yard with a lidar-degenerate corridor | Implemented ([2 Simulation](2_simulation.md#json-scenes)) |
| MuJoCo biped backend core (`--robot biped`, MJCF loading, IMU and joint encoders on the bus, fall health) | Implemented ([9 Bipeds](9_bipeds.md)) |
| Biped joint-level controller contract, example, contract kit | Implemented ([9 Bipeds](9_bipeds.md#controllers)) |
| Microduck ONNX policies, keyboard walking, Rerun view | Implemented ([9 Bipeds](9_bipeds.md#pollens-policies-onnx_policy)) |
| Biped ToF/camera, XL330 servo model, Gymnasium environment | Planned ([Bipeds](#bipeds)) |
| EKF fusion of magnetometer (heading), rangefinder and optical flow (GPS-denied) | Future, with EKF robustness work |
| Magnetometer calibration (hard/soft iron, current/throttle compensation; automated procedure; calibration for filters) | Implemented ([3 Configuration](3_configuration.md#magnetometer-calibration-sensorsmagnetometercalibration)) |
| Online (in-filter) magnetometer offset estimation to follow drift | Future, with EKF robustness work |
| IMU calibration (six-position plus thermal, startup gyro bias, bypass layer, staleness fingerprints) | Implemented ([3 Configuration](3_configuration.md#imu-calibration-sensorsimucalibration)) |
| Gyro scale/misalignment calibration on a simulated rate table | Future |
| Vehicle presets (micro, racing 5-inch, camera 10-inch, heavy-lift), FPV camera layer | Implemented ([3 Configuration](3_configuration.md#vehicle-presets)) |
| Battery monitor sensor; Rerun sensor markers and status indicators | Implemented ([3 Configuration](3_configuration.md#battery-monitor-sensorsbattery_monitor), [2 Simulation](2_simulation.md#viewing)) |
| Acro (rate-mode) controller for racing and freestyle handling (flips, rolls) | Future |
| Freestyle/acrobatic 5-inch preset | Implemented ([3 Configuration](3_configuration.md#vehicle-presets)) |
| Ground vehicles: rover, race car, tractor (`--robot`), Python tyre/suspension model, wheel encoders, keyboard driver, wheeled controller contract | Implemented ([8 Ground vehicles](8_ground_vehicles.md)) |
| Race circuit world with track, lap timing, track limits; opponent cars with the track follower (kinematic obstacles or full dynamic cars) | Implemented ([8 Ground vehicles](8_ground_vehicles.md#race-circuit-and-opponents)) |
| Farm field and off-road rover worlds; tractor implement (ASABE D497 draft) and towed trailer | Implemented ([8 Ground vehicles](8_ground_vehicles.md#tractor-implement-and-trailer)) |
| Wheel encoders on the sensor bus (estimator input) | Implemented ([8 Ground vehicles](8_ground_vehicles.md)) |
| Wheeled randomization, reference routes, wheeled batch experiments | Implemented ([8 Ground vehicles](8_ground_vehicles.md#routes-randomization-and-batch-runs)) |
| Multirotor randomization: per-axis inertia scaling can break the triangle inequality (about 6 % of seeds at `inertia_fraction_std` 0.1 with the default inertia; Gazebo then refuses the world); wheeled robots scale second moments instead | Known issue; fixing it changes multirotor draws |
| ApplyLinkWrench persistent wrenches accumulate (multirotor body drag and fixed-wing aerodynamics publish a delta every period, so long runs slow down quadratically); wheeled robots use one-step impulses | Known issue; fix proposed below |
| Reversible (3D) motors with negative thrust | Future (schema change) |
| Hexa/octocopter layouts | Implemented: general `vehicle.rotors`, hexa preset |
| Motor/propeller failure (stop, partial thrust, speed limit) | Implemented ([3 Configuration](3_configuration.md#motor-faults-motorsfaults)) |
| Fault-tolerant control (survive a lost motor by giving up yaw); integral action for persistent disturbances | Future (control algorithms) |
| Keyboard toggles for effects during keyboard flight (rotor failure, wind, GPS dropout, multipath, IMU faults, …) | Implemented ([4 Control](4_control.md#keyboard-effect-toggles)). Original notes: Notes: each fault model gets a live on/off override next to its schedule; the Tk window shows the key map and current state; toggles are logged as events and in Rerun's Sensor status tab so runs stay analysable; keyboard flight is real time, so these runs are not repeatable (scheduled faults remain the repeatable, lockstep option). Wind needs a configured wind section to toggle. |
| Take-off from the ground (removes the airborne-spawn sag) | Implemented ([2 Simulation](2_simulation.md#ground-start-and-take-off)) |
| Landing sequence (automatic descent, touchdown detection, disarm) | Implemented for the low-battery failsafe ([3 Configuration](3_configuration.md#low-battery-failsafe-failsafelow_battery)) |
| Landing-gear contact model; pilot-commanded landing key | Future |
| Quadratic body drag, translational lift, vortex ring state (blade flapping via Gazebo rotor drag) | Implemented ([3 Configuration](3_configuration.md#aerodynamics-aerodynamics)) |
| Non-flat terrain; moving ground and flying obstacles; keyboard-spawned flying object | Implemented ([2 Simulation](2_simulation.md#terrain-terrain-in-a-scene)) |
| Terrain-aware obstacles for flow/ground effect; obstacle shapes other than boxes | Future |
| Camera lens distortion, fisheye lenses, motion blur, rolling shutter, video latency | Implemented ([3 Configuration](3_configuration.md#camera-realism-sensorscamera)) |
| Other camera types: depth/RGB-D, stereo pair, thermal, segmentation; multiple cameras; equirectangular 360° | Future, with perception work |
| Lidar range noise, dropouts, motion distortion; Livox Mid-360-like layer | Implemented ([3 Configuration](3_configuration.md#lidar-realism-sensorslidareffects)) |
| Lidar rain/dust/fog clutter and attenuation, beam-spread edge ghosts, surface reflectivity | Implemented ([3 Configuration](3_configuration.md#weather-environmentweather)) |
| Lidar multiple returns (first/last/strongest/dual), per-point reflectivity output | Implemented ([3 Configuration](3_configuration.md#lidar-realism-sensorslidareffects)) |
| Lidar returns through vegetation or semi-transparent objects | Future (needs such scene objects) |
| Obstacle avoidance on a sensor-independent local 3D map (lidar now, depth camera later) | Future, with planning work |
| Payload pickup/drop (mass and centre-of-gravity changes) | Implemented: rigid hook, and tethered payload on a winch with swing ([3 Configuration](3_configuration.md#tethered-payload-on-a-winch-payloadtether)) |
| Slack-capable cable (segmented rope), gripper attach conditions | Future |
| Pickup/delivery sensors for autonomy: winch cable length (encoder), cable tension (force/torque sensor on the winch joint), hook latch state, AprilTag on the payload seen by a downward camera; automatic pickup/release logic using only these (today's latch check uses simulator truth, which is fine as latch physics but not as controller input) | Future, with autonomy work |
| Slung-load swing damping (controller) | Future, with controller work |
| Quadplane autopilot polish: transition and return overshoot, energy-based (TECS) altitude/airspeed control, coordinated turns | Future, with controller work |
| Keyboard battery drain/refill; infinite battery option | Implemented ([4 Control](4_control.md#keyboard-effect-toggles)) |
| Battery and IMU temperature effects (with [ / ] ambient keys) | Implemented ([3 Configuration](3_configuration.md#temperature-effects)) |
| Fixed-wing VTOL (quadplane) inspired by the IMS Kite/Falziot (2.99 m span, 17 kg empty, <25 kg MTOW, 60 km/h stall, 65-80 km/h cruise): general rotor list (4 lift + pusher), wing/tail/control-surface aerodynamics, airspeed sensor, transition and fixed-wing baseline control, large world. Public specs omit rotor layout, motors, propellers, battery, wing area, and inertias, so it is a plausible model, not a calibrated one | Implemented 2026-10-21 (steps below) |
| VTOL step 1: general N-rotor vehicle schema (per-rotor position, axis, direction); quad becomes one rotor list; enables hexa/octo | Implemented ([3 Configuration](3_configuration.md#vehicle-and-motors)) |
| VTOL step 2: pitot airspeed sensor; wing/tail/control-surface aerodynamics and servos | Implemented in Python (Beard & McLain coefficient model via ApplyLinkWrench, which follows RobotLab's wind) instead of Gazebo LiftDrag ([3 Configuration](3_configuration.md#fixed-wing-and-quadplanes-fixed_wing)) |
| VTOL step 3: Kite-like quadplane preset (derived parameters) and a kilometre-scale world | Implemented (`kite_quadplane.json`, `worlds/airfield.json`) |
| VTOL step 4: minimal baseline hover / transition / cruise control, replaceable through the algorithm plug-in API | Implemented ([4 Control](4_control.md#quadplane-baseline-autopilot)) |
| VTOL step 5: Gazebo verification of stall speed, cruise power, and endurance against the published figures | Implemented ([3 Configuration](3_configuration.md#kite-like-quadplane-preset)): 62 vs 60 km/h minimum speed, 672 W cruise, ≈183 vs 180 min |
| Radio-link delay/loss and failsafes; GNSS jamming/spoofing | Out of scope (user decision, 2026-10-20) |
| Barometer propeller-wash and airspeed errors | Implemented ([3 Configuration](3_configuration.md#barometer-sensorsbaro)) |
| GPS blockout zones, multipath jumps, scheduled IMU faults | Implemented ([3 Configuration](3_configuration.md#fault-injection)) |
| EKF robustness: GPS gate lock-out recovery, fault detection, IMU sample-gap handling | Future (exposed by fault runs, see [5 Estimation](5_estimation.md#running-it)) |
| Geometry-based (ray-traced) multipath | Not planned |
| Fixed controller rate, separate position-loop rate, state and command latency | Implemented ([4 Control](4_control.md#controller-timing-and-latency)) |
| Sensor delivery delay to the EKF | Implemented with the sensor bus; the built-in EKF rejects GPS older than its state (no re-propagation) |
| Lockstep (deterministic) simulation stepping | Implemented ([2 Simulation](2_simulation.md#lockstep-simulation)); use it for timing-sensitive work (gain tuning, latency margins, estimator-driven control) |
| Lockstep keyboard flight (real-time pacing cap with interactive input) | Future |
| Measure Python pipeline delay in real-time mode (queue wait, processing time, publish lag behind Gazebo) | Queue wait and processing time implemented (`summary.json.loop_timing`, [2 Simulation](2_simulation.md#real-time-loop-timing)); publish lag behind Gazebo future |
| Battery voltage sag, body drag without wind, plausible motor/prop preset | Implemented ([3 Configuration](3_configuration.md#battery-and-powertrain-battery)) |
| Dryden-style turbulence, ground effect | Implemented ([3 Configuration](3_configuration.md#turbulence-windturbulence)) |
| Obstacle-aware ground effect | Future |
| Low-battery failsafe: warn, land, return home and land | Implemented ([3 Configuration](3_configuration.md#low-battery-failsafe-failsafelow_battery)) |
| IMU bias instability, scale/misalignment, g-sensitivity, saturation, sample loss and jitter | Implemented ([3 Configuration](3_configuration.md#imu-imperfections-sensorsimuimperfections)) |
| GPS velocity errors, receiver status, RTK, dual-antenna heading, latency | Implemented ([3 Configuration](3_configuration.md#gps-receiver-velocity-status-rtk-heading)) |
| Magnetometer time-varying interference and structure anomalies | Implemented ([3 Configuration](3_configuration.md#magnetometer-sensorsmagnetometer)) |
| ESC update rate, command resolution, RPM telemetry | Implemented ([3 Configuration](3_configuration.md#esc-command-path-and-telemetry-motorsesc)) |
| Per-run vehicle randomization, centre-of-mass offset, per-rotor spread | Implemented ([3 Configuration](3_configuration.md#model-mismatch-and-randomization)) |
| `GazeboSession` (launch/readiness/clock/pause/cleanup, `sensors`/`truth` namespaces) | Proposed |
| Sensor descriptions, stream status, byte budgets, camera/lidar/contact/truth channels | Proposed |
| Estimator/controller plug-ins on a typed sensor bus (serial dispatch on the mission thread) | Implemented ([7 Experiments](7_experiments.md#algorithm-plug-ins-algorithms)) |
| `AlgorithmRunner` with per-algorithm worker threads and declared outputs | Proposed (the serial runner covers current needs and is deterministic in lockstep) |
| Velocity mode routed through exclusive control; `rotor_speed` mode | Proposed |
| Experiment configuration files (`configs/experiments/`): batch sweeps, aggregation, baselines | Implemented ([7 Experiments](7_experiments.md#batch-experiments-and-baselines)) |
| Estimator-driven control | Implemented ([7 Experiments](7_experiments.md#algorithm-plug-ins-algorithms)) |
| Estimation (NEES/NIS) and control metrics against truth | Implemented ([7 Experiments](7_experiments.md#metrics-metricsjson)) |
| Run health verdict (flip, hard impact, obstacle contact, below ground, left ground area, non-finite values, saturation, drops); batch runs exclude failed runs and `--check` fails on them | Implemented ([7 Experiments](7_experiments.md#run-health-verdict-health)) |
| Opt-in Gazebo regression suite pinning verified numbers (lockstep) | Implemented (`tests/integration/test_gazebo_regression.py`, see the README) |
| Split the Gazebo mission loop (`experiments/gazebo.py`) into pipeline stages under the regression suite | Implemented ([2 Simulation](2_simulation.md#mission-lifecycle)); verified byte-identical lockstep outputs |
| Lockstep determinism: command-topic start-up barrier, deterministic message order with duplicate removal, simulation-time thrust republishing; `no_liftoff` and `tracking_lost` health findings | Implemented ([2 Simulation](2_simulation.md#lockstep-simulation), [7 Experiments](7_experiments.md#run-health-verdict-health)) |
| Offline estimator replay of recorded runs (`robotlab-replay`); plug-in debug channel (`context.log`) | Implemented ([7 Experiments](7_experiments.md#offline-replay)) |
| Plug-in contract test kit and examples; comparison reports for batches and multi-estimator replay | Implemented ([7 Experiments](7_experiments.md#writing-a-plug-in-examples-and-the-contract-test-kit)) |
| Typed, validated plug-in options declared by each plug-in (examples reject unknown keys today) | Proposed |
| Gazebo-side lockstep barrier (`RobotlabLockstep` gz-sim plugin) so commands are read before each step | Implemented ([2 Simulation](2_simulation.md#lockstep-simulation)) |
| Audit remaining Gazebo defaults (atmosphere, magnetic table, solver and contact settings) | Done ([2 Simulation](2_simulation.md#simulator-environment-audit)): site air density by default, sample-timing warnings, explicit physics engine settings |
| Lockstep performance on large worlds (pose-message volume) | Future (simulation robustness) |
| Gazebo process cleanup and hang detection | Implemented ([2 Simulation](2_simulation.md#stopping-and-cleanup)); a simulator-side command timeout (for attaching to a running Gazebo) remains future |
| Sensor delivery latency, jitter, clock offsets, cross-stream reordering | Implemented ([7 Experiments](7_experiments.md#sensor-bus-and-delivery-timing-sensor_timing)) |
| Waypoint-sequence missions / circuit laps; step, circle, figure-eight, chirp, doublet references | Implemented ([7 Experiments](7_experiments.md#reference-missions-mission)) |
| Allocation helpers exposing achieved wrench and residuals | Future |
| Perception, planning (behavior → global → local), obstacle avoidance, RL | Future (placeholder packages) |
| Spatial wind and calibrated aerodynamics | Future |
| GPS receiver accuracy consistent with the configured GPS error model | Implemented (`receiver.uere_m: "auto"`, [3 Configuration](3_configuration.md#gps-receiver-velocity-status-rtk-heading)) |
| EKF handling of time-correlated GPS error (e.g. Gauss–Markov GPS-bias states); with white-noise GPS the filter is overconfident (NEES ≈ 150 vs ≈ 15 on `step_wind_seeds`) | Proposed (found 2026-10-22) |
| Lift-rotor thrust depending on axial inflow (climb, descent, forward flight), as pushers already do | Proposed (review 2026-10-22) |
| Calibrated landing contacts (friction, restitution, contact softness) | Proposed (review 2026-10-22) |
| Site-accurate magnetic declination and local gravity (Gazebo table gives 0° vs about +1°; project uses 9.81 vs about 9.80 m/s²) | Proposed (review 2026-10-22; gravity is a project convention) |
| Pose ingress only for needed models | Implemented: `dynamic_pose/info` (non-static models) and obstacle transforms logged only when they move; pose handling 1.33 → 0.79 ms per message on the tethered payload flight |
| Deterministic contacts in lockstep (the `moving.json` collision diverges between identical runs from the contact on) | Proposed (found 2026-10-22) |
| Batched telemetry/command JSONL writes | Dropped (measured 2026-10-22): JSON serialization and writes cost about 0.09 ms per 250 Hz tick and Python already buffers the files; batching would save about 1 %. The lockstep thrust heartbeat costs 0.05 ms per tick (a cProfile figure of 1.9 ms was an artifact around Gazebo's C++ transport calls). Message handling averages 1.1 ms in lockstep |
| Typed `MissionParts` (about 40 `Any` fields hide the mission wiring from mypy) | Proposed (review 2026-10-22) |
| Split the drone mission set-up in `experiments/multirotor/mission_run.py` into smaller parts | Implemented 2026-12-24: `mission_run.py` lists the steps and `mission_parts.py` builds the parts; the same for wheeled robots (`wheeled_parts.py`, `opponent_parts.py`). Shared steps are in `experiments/common/mission_setup.py` |
| Speed 1: cheaper Rerun recording, together with splitting `GazeboRerunRecorder` into smaller parts. Record fast streams less often (e.g. the EKF estimate at 50 Hz instead of 200 Hz) and allow turning recording off in batches. The `.jsonl` files keep all data | Proposed, next (2026-12-24). Recording takes about 9 of 23 s in a 40 s drone run with the EKF, and 0.4 ms of each 4 ms step in the car race |
| Speed 2: measure again after speed 1, and stop if it is good enough | Proposed (2026-12-24). Today a race with 3 kinematic opponents runs at 1.1–1.25× real time, with 3 dynamic ones at 0.9× |
| Speed 3: run Gazebo inside the Python process (`gz.sim8` bindings), without messages between two programs | Not planned now (2026-12-24): a large rewrite of sensor input and commands. Worth it for many dynamic opponents or reinforcement learning. Most waiting is on messages: Gazebo alone simulates 40 s in about 0.5 s, a full run takes about 10 s |
| Clear error when a world generated for lockstep is opened with `--world` (today: "run ended early") | Proposed (found 2026-12-24) |
| Short "Sensors and noise assumptions" section for plug-in authors, and an optional per-sensor `datasheet` (`context.sensors[kind].datasheet`) with a covariance helper | Proposed (review 2026-10-22; datasheet is a schema addition, needs approval) |
| Generated API reference for the plug-in contract (context, samples, protocols) | Proposed (review 2026-10-22) |

## Gazebo session

```text
Experiment / mission / user controller
    ├── session.sensors: typed measurement channels
    ├── session.control: exclusive handle for the configured mode
    └── session.truth:   explicit optional evaluation/control input
                     │
                GazeboSession
    ├── transport subscriptions and publishers, bounded buffers, decoding
    ├── clock, readiness, pause, lifecycle, command arbitration
    └── observers → recorder / Rerun
                     │
                   Gazebo (physics, contacts, sensors, motors)
```

| Proposed module | Ownership |
| --- | --- |
| `simulation/gazebo/transport.py` | Native subscriptions, ingress times/sequences, dispatch |
| `simulation/gazebo/session.py` | Launch, readiness, clock, cleanup, sensor/truth namespaces |
| `experiments/harness/algorithms.py` | Runner, serial workers, connections, health, outputs |
| `control/allocation.py` | Explicit body-wrench → rotor-thrust allocation |

```python
with GazeboSession.launch(experiment="configs/experiments/circuit.json",
                          control_mode="rotor_thrust") as sim:
    sim.wait_ready(required=["imu", "gps"], timeout_wall_s=30)
    with sim.sensors.imu.subscribe(capacity=2048, overflow="error") as imu:
        with sim.control.acquire() as control:
            for sample in imu:
                control.send(RotorThrusts(controller.update(sample)), lifetime_sim_s=0.05)
```

**Lifecycle:** validate config → generate SDF → subscribe/advertise → launch
paused → transport/clock ready → subscribe algorithms → unpause → await
required sensors → run. Pause must not look like transport failure. Cleanup
is idempotent and releases readers, workers, publishers, recorder, and the
owned process even after partial startup. Keep the private transport
partition. First release: launch and close only; no attach (needs a
simulator-side command timeout, since a killed Python process cannot run its
watchdog), reset, or deterministic `step(n)`. Time reversal faults the
session; epochs leave room for a later reset API.

Saved `--world` files: never silently replace drone properties; validate the
required model, topics, and mode and record an extracted manifest.

## Sensor channels

Every sample carries stream ID, sequence (from 1, counted before decode or
queue loss so gaps are visible), epoch, integer source simulation time,
monotonic receipt time (diagnostics only), frame ID, immutable payload with
read-only arrays, and status. Never substitute receipt time for missing
simulation time; never invent status, covariance, or health Gazebo lacks.

| Channel | Payload |
| --- | --- |
| `sensors.imu` | `ImuReading`: specific force, angular rate in IMU axes |
| `sensors.gps` | `GpsReading`: lat/lon degrees, geodetic altitude m, optional velocity/status/covariance |
| `sensors.camera` | `CameraFrame`: owned RGB uint8 H×W×3, calibration ID, optical frame |
| `sensors.lidar` | `LidarScan`: raw ranges, angular/range limits, sensor frame |
| `sensors.contacts` | `ContactBatch`: collision pairs at the source time |
| `truth.odometry` | `TruthState`: world position/velocity, xyzw attitude, body rate |

- `SensorDescription` per stream: frame, payload type, nominal rate, mount
  position and quaternion, calibration (camera intrinsics plus explicit
  sensor-to-optical rotation: implemented as `CameraCalibration`,
  `SENSOR_FROM_OPTICAL`, and `extrinsics`, see
  [7 Experiments](7_experiments.md#algorithm-plug-ins-algorithms)). Frame IDs such as `drone/imu`, `drone/body`,
  `drone/camera_optical`, `world`.
- Raw measurements are preserved; body/world conversions are explicit named
  helpers. An off-centre accelerometer is not made body-origin by rotation.
  Verify Gazebo frame and gravity semantics at ingress with rotated mounts.
- Configured noise/bias describe the simulator, never an automatically known
  correction or estimator covariance.

Planned additions to the implemented `Channel`/`Subscription`:
`ChannelStatus`/`SubscriptionStatus`, `SensorDisabled` and `UnknownStream`
errors, lost-sequence ranges in `StreamOverflow`, ingress-gap failure for
`error` readers, per-stream ingress buffers with image byte budgets, decode on
internal workers, and a `snapshot()` of latest readings with individual ages
(never presented as synchronized). Time may repeat within a stream but never
decrease. An async-iterator adapter can follow the blocking API.

## Algorithm runner

```python
with AlgorithmRunner() as runner:
    fusion = runner.add("state_estimator", required=True)
    estimates = runner.output("state", EstimatedState, producer=fusion)
    fusion.connect("imu", session.sensors.imu, on_imu, payload_type=ImuReading, capacity=2048)
    fusion.connect("gps", session.sensors.gps, on_gps, payload_type=GpsReading, capacity=128)
    runner.start()
    # mission loop calls runner.check_health() while owning the simulator
```

- Each worker owns one subscription per port and invokes handlers serially,
  round-robin over nonempty queues: arrival processing, not timestamp sorting
  or implicit fusion. Different algorithms may run concurrently. No user code
  runs on transport callbacks.
- Unique names; duplicate ports, payload-type mismatches, disabled sensors,
  and changes after start fail. Handlers return `None`; publishing is explicit.
- Outputs are declared before start under `algorithms/<algorithm>/<output>`,
  single-writer, cannot shadow `sensors`/`truth`, and no worker cycles.
  `publish_from(sample, payload, frame_id=...)` keeps the input's time and
  epoch and records provenance; fusion outputs use explicit time and parents.
  Do not stamp an estimate with a delayed GPS time.
- A required worker's exception, overflow, or contract violation makes
  `check_health()` raise `AlgorithmFailed`; the owner stops thrust and
  terminates Gazebo. Optional observers detach on failure. Handlers must
  cooperate with shutdown; a timeout is reported, never claimed as killed.
- Record gaps, queue high-water marks, counts, decode failures, handler
  duration, dispatch age, failures, and provenance. Recording/Rerun schema
  changes need an explicit migration.

**Stages:** envelopes/decoders → channels with fake transport → session
extraction → worker connections → sensor-driven estimation experiment →
estimator-driven control. Preserve CLI behavior and timestamp contracts.
Do not build a universal Gazebo/MuJoCo interface.

## Control modes

| Mode | Command | Inner loop |
| --- | --- | --- |
| `rotor_thrust` (primary, implemented) | `RotorThrusts(thrust_n)` | User algorithm |
| `velocity` (implemented without exclusive handle) | `BodyVelocity(linear_mps, yaw_rate_rps)` | Gazebo native controller |
| `rotor_speed` (advanced) | `RotorSpeeds(rad_s)` | User algorithm via the same actuator adapter |

Mode is fixed per session; exactly one writer. The waypoint runner should use
the same exclusive mechanism. A world-velocity helper needs an explicit,
fresh attitude source rather than silently reading truth. Rotor-state
telemetry should be a separate `actuators.rotor_state` channel with explicit
provenance. Estimator-driven control: the experiment acquires the thrust
handle and gives the controller a narrow command adapter, replacing the truth
controller; stale estimates must stop command submission even while
heartbeats continue.

## Experiment configuration

Three files with distinct ownership: `worlds/circuit.json` (geometry),
`configs/vehicles/quad_x.json` (vehicle, implemented), and
`configs/experiments/circuit.json` (scene, spawn, environment, mode, mission,
recording, timing; references the drone file). Resolve file references
relative to the containing file; apply defaults → files → CLI overrides; save
the resolved result and a hash per run. Possible later schema extensions:
arbitrary rotor lists with per-rotor axis/direction, full inertia matrices,
sensor quaternions, spawn attitude (reject nonzero initial velocity until
tested). Expose typed overrides, never raw SDF strings.

## Planning and autonomy

Waypoint sequences for circuit laps come first, then local obstacle
avoidance using perception output. Intended flow: behavior selection →
global route → local trajectory → controller, with perception supplying
observations and estimation supplying state. Validate each step in Gazebo
before claiming autonomous laps or realistic wind response.

## Bipeds

Approved plan (2026-10-25) after the MuJoCo backend core ([9 Bipeds](9_bipeds.md)):

1. **Controller contract:** implemented ([9 Bipeds](9_bipeds.md#controllers)).
2. **Pollen's policies:** implemented with keyboard walking and a Rerun
   view ([9 Bipeds](9_bipeds.md#pollens-policies-onnx_policy)); walking is
   about a third of the commanded speed on MuJoCo position actuators.
   Next: a Python XL330 servo model (back-EMF, voltage limit, friction) to
   compare with, and an attitude filter so `sensors` mode can stand.
3. **Sensors:** the 8×8 time-of-flight sensor and the head camera (MuJoCo
   rendering).
4. **RL:** a Gymnasium environment in `rl` over the same loop.

## Ground vehicles

Next steps after the vehicle core ([8 Ground vehicles](8_ground_vehicles.md)):

- **Terrain features:** surface patches drawn on terrain, climbable steps,
  embankments (ditches are implemented: [2 Simulation](2_simulation.md#terrain-terrain-in-a-scene)).
- **More implements:** chisel plough, harrows, seeders (ASABE D497
  coefficients per tool), vertical soil forces, PTO power.
- **Faster ego loop:** with kinematic opponents a three-opponent race runs
  at 1.06× real time unthrottled; the ego's own Python loop (about 1.7 ms
  per 4 ms period, the wheel model 0.7 ms of it, mostly NumPy call
  overhead on 4-element arrays) is now the main cost. A scalar or
  compiled wheel model would help but must reproduce the pinned numbers.
- **Persistent wrenches:** move multirotor body drag and fixed-wing
  aerodynamics off accumulating ApplyLinkWrench deltas (one-step impulses
  as for wheeled robots, or a small replace-semantics Gazebo plugin).

