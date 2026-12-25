# 1. Overview

RobotLab simulates robots so that you can write and test algorithms for them.
You write an **estimator** (where is the robot?) or a **controller** (what
should the motors do?). RobotLab does the rest:

```text
simulator → sensors with errors → your estimator → your controller → motors
                                        ↓                  ↓
                                  scores, recordings, and a health check
```

To just try it, read the [README](../README.md). To write a filter, start with
[10 Your first filter](10_first_filter.md).

| Guide | Contents |
| --- | --- |
| [2 Simulation](2_simulation.md) | How a run works, worlds, sensors, viewing, result files |
| [3 Configuration](3_configuration.md) | All settings |
| [4 Control](4_control.md) | Drone controllers |
| [5 Estimation](5_estimation.md) | Filters |
| [6 Roadmap](6_roadmap.md) | What is not done yet |
| [7 Experiments](7_experiments.md) | Plug-in rules, missions, scores, comparing |
| [8 Ground vehicles](8_ground_vehicles.md) | Rover, car, tractor |
| [9 Bipeds](9_bipeds.md) | Two-legged robots |
| [10 Your first filter](10_first_filter.md) | Tutorial |
| [11 Command list](11_commands.md) | Commands to copy |

## What works today

| Area | What you can do |
| --- | --- |
| Drones | Fly quads, hexacopters, and a quadplane. Presets from 30 g to 6 kg. Race through gates against opponents |
| Wheeled robots | Drive a rover, race car, or tractor, with tyres, suspension, opponents, trailer, and plough |
| Two-legged robots | Stand, or walk with a ready-made policy |
| Sensors | IMU, GPS, barometer, compass, distance, optical flow, camera, 2D and 3D lidar, airspeed, battery, rotor speed, wheel and joint encoders |
| Sensor errors | Noise, bias, drift, temperature, delay, lost samples, wrong mounting, and calibration to fix them |
| Physics | Battery, motor delay, air drag, ground effect, wind, turbulence, off-centre load, random differences between vehicles |
| Faults | GPS loss and jumps, IMU faults, damaged or stopped motors |
| Your algorithms | Estimators and controllers as plug-ins; fly on the truth or on your estimate |
| Testing | Scored missions, recordings to replay, batches of runs, and comparison with stored results |
| Safety net | A health check says whether the robot crashed, flipped, or got lost |

**Not there yet:** perception, planning, obstacle avoidance, and reinforcement
learning. Those packages are empty ([6 Roadmap](6_roadmap.md)).

**Truth and estimates.** Controllers get the true state, unless you set
`algorithms.control_state_source` to `estimate`. Estimators never get the truth.
It is used only to make sensor readings and to calculate scores.

## Code organization

The short version:

| Folder | Contents |
| --- | --- |
| `src/robotlab/estimation/`, `control/` | Algorithms. **Yours go here** |
| `src/robotlab/sensors/` | How sensors behave, and their errors |
| `src/robotlab/simulation/` | The robots and worlds, for Gazebo and MuJoCo |
| `src/robotlab/experiments/` | Runs a mission: connects simulator, algorithms, and recording |
| `src/robotlab/evaluation/` | Scores |
| `src/robotlab/visualization/` | Rerun and the keyboard windows |
| `configs/` | Settings files to combine |
| `worlds/` | Scenes |
| `tests/` | Tests |

Every file:

```text
src/robotlab/
├── cli/                    # Argument parsing: `robotlab` (gazebo.py), `robotlab-batch`
│                           #   (batch.py), `robotlab-replay` (replay.py), `robotlab-magcal`
│                           #   (magcal.py), `robotlab-imucal` (imucal.py),
│                           #   `robotlab-eval-estimators` (eval_estimators.py),
│                           #   `robotlab-check-model` (check_model.py), `robotlab-plot` (plot.py),
│                           #   `robotlab-export-euroc` (export_euroc.py); shared exit
│                           #   statuses and SIGTERM handling (common.py)
├── core/                   # Small shared types: frames, gravity, vehicle properties,
│                           #   measurement samples and every bus payload type
│                           #   (measurements.py), WGS84 ↔ local ENU (geodesy.py), rotor
│                           #   commands, JSON codec (serialization.py), wheel commands
│                           #   (wheeled.py), wheeled vehicle properties
│                           #   (wheeled_vehicle.py), joint targets and legged properties
│                           #   (legged.py), battery state, run-health limits
├── sensors/                # Sensor models, by sensor; Gazebo decoding (gazebo.py)
│   ├── bus/                # Sensor bus (delivery delay, clock offsets) and streams
│   ├── imu/                # Errors, imperfections (saturation, timing), temperature,
│   │                       #   faults, vibration (each an ImuPerturbation, applied as
│   │                       #   one ordered chain), applying a calibration
│   ├── gnss/               # Position error, receiver (velocity, status, RTK, heading),
│   │                       #   multipath, dropout, fault zones
│   ├── magnetometer/       # Errors, magnetic anomalies, applying a calibration
│   ├── imaging/            # Camera and lidar effects Gazebo does not render
│   └── barometer.py, airspeed.py, optical_flow.py, battery_monitor.py,
│                           #   esc_telemetry.py, wheel_encoders.py, joint_encoders.py
├── dynamics/               # Models of motion as formulas, with derivatives (model.py,
│                           #   rotation.py), the drone (multirotor.py), the car (car.py), a pendulum
│                           #   (examples/), comparison with a flight (flight_check.py)
├── estimation/
│   ├── interface.py        # StateEstimator plug-in contract, Innovation
│   ├── examples/           # starter_filter (docs/10), imu_gps_filter, wheel_odometry_filter,
│   │                       #   complementary_estimator (full plug-in), imu_low_pass (smoothing)
│   ├── magnetometer_calibration.py  # Hard/soft iron and interference fits
│   ├── imu_calibration.py  # Static IMU calibration fit
│   ├── smoothing.py        # Smoothing filters: contract, chains, for whom
│   ├── attitude.py         # IMU tilt filter (bipeds' "estimate" control state)
│   ├── lie.py              # SO(3) helpers: skew, right Jacobian and its inverse
│   ├── filter/             # Reusable for any predict/update filter: node (timing, held
│   │                       #   driving readings), measurement conversion, the `filter`
│   │                       #   plug-in; math: state_layout (named blocks), models
│   │                       #   (GPS, baro, magnetometer), kalman (gated update)
│   └── gps_imu_ekf/
│       └── ekf.py          # The EKF: only a RecursiveFilter (run by filter/)
├── evaluation/             # Scoring against truth: estimation (NEES/NIS), control,
│                           #   truth interpolation, effective IMU bias, run health
│                           #   verdict (health.py; bipeds: biped_health.py)
├── control/
│   ├── interface.py        # RotorController plug-in contract, ControlState
│   ├── examples/           # Example controllers, one per contract: cascaded_pd_rotor_,
│   │                       #   speed_yaw_wheeled_, pose_hold_legged_controller
│   ├── references.py       # Mission reference trajectories (analytic derivatives)
│   ├── waypoint.py         # Waypoint → body-velocity feedback (native mode)
│   ├── cascade.py          # Controller made of three replaceable parts, and their contracts
│   ├── manual_loops.py     # The built-in parts: position loop, attitude loop, mixer
│   ├── manual.py           # The built-in controller, made of those parts
│   ├── requests.py         # Pilot sticks (FlightCommand)
│   ├── timing.py           # Fixed-rate ticks, state/command latency buffers
│   ├── drone.py            # Exclusive thrust handle, receipts, publication worker
│   ├── legged.py           # LeggedController plug-in contract, state, WalkCommand
│   ├── legged_hold.py      # Built-in "hold": keep the start keyframe's targets
│   ├── legged_keyboard.py  # Held keys → ramped WalkCommand
│   ├── onnx_policy.py      # Exported RL policy runner (Microduck contract)
│   ├── wheeled.py          # WheeledController plug-in contract, state, DriverCommand
│   └── wheeled_keyboard.py # Keyboard driver and steering geometry
├── perception/             # Placeholder: images and point clouds
├── planning/               # Placeholder: global_planning, local_planning, behavior
├── rl/                     # Placeholder: environments, rewards, training, policies
├── simulation/
│   ├── battery.py          # LiPo pack voltage, current, state of charge
│   ├── aerodynamics.py     # Ground effect, Dryden-style turbulence
│   ├── powertrain.py       # Battery speed limit and ground effect on motor speeds
│   ├── esc.py              # ESC update rate and command resolution
│   ├── randomization.py    # Per-run true vehicle vs nominal (model mismatch)
│   ├── racing_line.py      # Line and speed of drone race opponents
│   ├── mujoco/             # Bipeds: settings (config.py), MJCF scene loading and edits
│   │                       #   (scene.py), truth and IMU readout (state.py), test biped
│   ├── wheeled/            # Wheeled robots: presets and validation (config.py), tyres,
│                           #   ground ray casts and surfaces, actuators, the vehicle model,
│                           #   spawn poses, reference rigid-body integrator
│   └── gazebo/
│       ├── config/         # Drone JSON settings: defaults, file merging, checks
│       ├── properties.py   # Resolved vehicle properties
│       ├── world.py        # Scene loading and world composition
│       ├── vehicle.py      # Drone SDF: body, rotors, motors, native controller
│       ├── body_sensors.py # Sensor SDF, for drones and wheeled robots
│       ├── payload_model.py  # Payload box, cable, and winch SDF
│       ├── race_models.py  # Gates and opponents of a drone race
│       ├── wheeled_vehicle.py  # Wheeled-robot SDF: chassis, wheels, opponents
│       ├── hitch_models.py # Trailer and plough SDF
│       ├── wheel_shapes.py # Wheel cylinders shared by vehicles and trailers
│       ├── actuators.py    # Thrust → motor-speed transport adapter
│       ├── wind.py         # Seeded wind targets and native wind commands
│       ├── sdf.py          # XML-building helpers
│       ├── environment.py  # Child-process library environment (Snap fix)
│       ├── process.py      # Owned gz sim process: parent-death signal, complete stop
│       ├── ingress.py      # Topic subscriptions into one bounded, counted queue; gz command
│       ├── stepping.py     # Lockstep stepping, start-up subscriber barrier
│       ├── plugins.py      # RobotLab Gazebo plugins: location, build, barrier choice
│       └── messages.py     # Gazebo timestamp/vector adapters
├── experiments/            # Orchestration (see experiments/__init__.py for the map)
│   ├── run.py              # Entry point: run settings (GazeboConfig), dispatch by robot kind
│   ├── harness/            # What plug-in authors use: algorithms.py (loading, context,
│   │                       #   runner, estimate-driven state), algorithm_debug.py, algorithm_errors.py,
│   │                       #   run_evaluation.py (metrics.json), replay.py and
│   │                       #   replay_log.py (robotlab-replay), euroc_export.py
│   │                       #   (robotlab-export-euroc), comparison.py,
│   │                       #   batch.py (robotlab-batch), observers.py (extra live
│   │                       #   estimators), estimator_benchmark.py (scenario benchmark)
│   ├── common/             # Shared by several robots: run_setup.py (option checks, world),
│   │                       #   sensor_pipeline.py (error/fault models → recording → bus),
│   │                       #   mission_setup.py (steps and parts all Gazebo missions share),
│   │                       #   gazebo_helpers.py, mission.py (reference clock),
│   │                       #   schedule.py, loop_timing.py, interrupts.py, exit_reason.py
│   ├── multirotor/         # Drone missions: mission_run.py (the steps), mission_parts.py
│   │                       #   (builds each part), mission_loop.py (runs them),
│   │                       #   rotor_mission.py, rotor_loop.py, takeoff.py, failsafe.py,
│   │                       #   vehicle_forces.py, run_summary.py, keyboard_flight.py,
│   │                       #   effect_toggles.py, flying_object.py, race.py (opponents,
│   │                       #   start, and referee of a drone race)
│   ├── wheeled/            # Rover/car/tractor: wheeled_run.py (the steps), wheeled_parts.py
│   │                       #   and opponent_parts.py (build each part), controllers.py
│   │                       #   (choice of controller), wheeled_mission.py (runs them),
│   │                       #   wheeled_summary.py, opponents.py, trailer.py
│   ├── biped/              # MuJoCo bipeds: biped_run.py, biped_loop.py, biped_keyboard.py
│   └── calibration/        # robotlab-imucal / robotlab-magcal procedures and their session
├── testing/
│   ├── plugins.py          # Plug-in contract test kit (synthetic data, no Gazebo),
│                           #   including check_wheeled_controller, check_legged_controller
│   ├── scenarios.py        # Estimator scenario suite: scenarios, sensor selection, scores
│   ├── candidates.py       # Estimator candidates (options, sensors, limits) for the suite
│   ├── synthetic_scene.py  # Ray-cast ground + boxes for synthetic ray sensors
│   ├── synthetic_sensors.py  # Truth → bus payloads for every sensor stream
│   └── trajectories.py     # Truth trajectories (hover, straight, circle)
└── visualization/
    ├── gazebo_rerun.py     # The Rerun recorder missions talk to; passes work to the views:
    ├── rerun_stream.py     #   file, live viewer, time, and graph samples
    ├── rerun_layout.py     #   arrangement of the window
    ├── scene_view.py       #   vehicle, sensor mounts, obstacles
    ├── message_view.py     #   Gazebo messages: motion and sensors
    ├── estimate_view.py    #   estimator output next to the truth
    ├── path_view.py        #   the line a vehicle leaves behind
    ├── null_recorder.py    # Records nothing (--no-recording)
    ├── flight_plots.py     # One picture that compares runs (robotlab-plot)
    ├── wheeled_rerun.py    # Wheeled-robot Rerun layout (wheels, surfaces, plots)
    ├── biped_rerun.py      # Biped Rerun view (MuJoCo geoms, trunk/command plots)
    ├── driving_keyboard.py # Tk driving window
    └── keyboard.py         # Tk keyboard window (key/focus state only)

tools/                      # Start script for the VS Code debugger (docs/13_debugging.md)
gazebo_plugins/             # C++ gz-sim system plugins (lockstep barrier, held body force); built into
                            #   build/gazebo_plugins by robotlab-build-plugins
configs/                    # Layerable drone JSON configurations, by topic:
├── vehicles/               #   airframes: micro, racing_5in, 10in_4s, heavy_lift, battery_low
│                           #   (quad_x.json lists every default)
├── sensors/                #   sensor errors, barometer, vibration
├── faults/                 #   GPS dropout/blockout/multipath, IMU faults
├── environment/            #   wind, turbulence
├── control/                #   controller timing and latency
├── scenarios/              #   named combinations using "extends"
├── missions/               #   reference missions (step, square, circuit lap, chirp, ...)
├── algorithms/             #   estimator/controller plug-in setups
└── experiments/            #   batch experiment files (robotlab-batch)
baselines/                  # Stored batch metric baselines for regression checks
worlds/                     # Authored JSON scenes and saved SDF worlds
docs/                       # These numbered documents
tests/unit/<package>/       # Unit tests grouped by package
tests/integration/          # Multi-component and opt-in Gazebo/GUI tests, including
                            #   the Gazebo regression suite (test_gazebo_regression.py)
outputs/                    # Generated worlds, recordings, telemetry (not committed)
```

## Responsibilities and dependencies

| Package | Responsibility | May import |
| --- | --- | --- |
| core | Frame conventions, gravity, small types shared by other packages | nothing |
| sensors | Describe, decode, or perturb measurements; never estimate | core |
| dynamics | Models of motion as formulas; no control or estimation | core |
| estimation / control / perception / planning / rl | Numerical algorithms, independent of Gazebo, Rerun, GUI, CLI, and processes | core, sensors, dynamics |
| simulation | Simulator-specific state, settings, SDF, and transport adapters | core, sensors |
| evaluation | Score runs against the simulator's true state | core, control, simulation |
| visualization | Observe and record data; never decide commands or run algorithms | core, sensors, control, simulation |
| experiments | Connect simulator, algorithms, and recording | everything except cli |
| testing | Check plug-ins and run test scenarios | everything except cli, visualization, and the empty packages |
| cli | Parse arguments and start experiments; nothing else | simulation, experiments, testing |

`tests/unit/test_import_directions.py` checks the last column. For example,
importing `simulation` in a controller makes it fail, because the controller
would then only work with a simulator. If two packages need the same type,
put it in the lower one, often `core`.

More rules:

- Gazebo and MuJoCo share no common interface. Gazebo is a separate program that
  sends messages; MuJoCo is called step by step. Two-legged robots run only in
  MuJoCo, and all others only in Gazebo.
- Gazebo, Rerun, and window libraries are imported only when needed. World
  generation and most tests therefore work without them.
- Gazebo's own motor and flight controller plugins belong to the simulator. They
  are not RobotLab algorithms.

## Adding an algorithm

| You want to write | Write | Start from |
| --- | --- | --- |
| A filter that predicts and corrects | A class with `predict_...`, `update_...`, and `state` | [Tutorial](10_first_filter.md), [5 Estimation](5_estimation.md#writing-your-own-filter) |
| A smoothing filter for one sensor | A class with `apply` | `estimation/examples/imu_low_pass.py`, [5 Estimation](5_estimation.md#smoothing-sensor-readings) |
| Another estimator, for example a learned one | A complete plug-in | `estimation/examples/complementary_estimator.py` |
| One part of a drone controller | A position loop, attitude loop, or mixer | `control/examples/integral_position_loop.py`, [4 Control](4_control.md#replacing-only-one-part) |
| A whole drone controller | A complete plug-in | `control/examples/cascaded_pd_rotor_controller.py` |
| A controller for a car, rover, or tractor | A complete plug-in | `control/examples/speed_yaw_wheeled_controller.py` |
| A controller for a two-legged robot | A complete plug-in | `control/examples/pose_hold_legged_controller.py` |

1. Put your code in `estimation/` or `control/`, or in any package that Python
   can import.
2. Select it in a settings file as `"package.module:Class"`.
3. Test the rules without a simulator: `check_estimator` or `check_controller`
   ([7 Experiments](7_experiments.md#writing-a-plug-in-examples-and-the-contract-test-kit)).
4. Improve it on recordings (estimators), then fly it.

Use only what your class is given: the sensor readings and the context. Never
read simulator messages or the truth.

## Conventions

- **Units:** metres, seconds, kilograms, radians.
- **World:** x east, y north, z up. Gravity is (0, 0, −9.81) m/s².
- **Robot:** x forward, y left, z up.
- **Attitude:** quaternions (x, y, z, w) rotate body vectors into world.
- **IMU:** the gyro gives the turn rate in the sensor's axes. The accelerometer
  gives specific force, Rᵀ(a − g): a robot standing still reads +9.81 m/s²
  upwards, not 0.
- **Time:** whole nanoseconds of simulation time, never the clock on the wall.
  An IMU reading holds from its own time until the next reading.
- **GPS:** latitude, longitude, and height above sea level. The world's origin is
  near Madrid at 650 m, so GPS height 650 m is z = 0.
- **Random numbers:** the Python models use a fixed seed, so runs can be
  repeated.

## Dependencies

Base: NumPy, SciPy, and Matplotlib (reads mesh textures for the Rerun
view). The `gazebo` extra adds pinned `rerun-sdk==0.24.1` and protobuf. The `gz` executable and `gz.transport13`/`gz.msgs10` bindings are
system prerequisites (ROS Jazzy, Python 3.12 here). The `mujoco` extra adds
pinned `mujoco==3.17.0` (CPU wheel) for bipeds; `policies` adds pinned
`onnxruntime==1.31.0` for the ONNX policy runner. The `dev` extra adds
pytest and black.

