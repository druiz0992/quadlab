# 2. Simulation, worlds, and recordings

This guide explains what happens during a run with drones, cars, and tractors:

- [what Gazebo does, and what Python does](#who-does-what);
- [the steps of a run](#mission-lifecycle);
- [real time and lockstep](#lockstep-simulation);
- [sensors](#sensors), [viewing](#viewing), and [worlds](#worlds);
- [the result files](#run-artifacts).

Commands are in the [command list](11_commands.md), and options in the
[README](../README.md#options).

## Who does what

| | Does |
| --- | --- |
| **Gazebo** | Physics (a step every 0.002 s), motors, collisions, and perfect sensors |
| **Python** | Realistic sensor errors, faults, battery, wings, wheels, your algorithms, scores, and recording |

The two programs exchange messages. ROS is not used at run time, only its Gazebo
libraries.

The default drone weighs 1.54 kg. For collisions it is one box of
0.48 × 0.48 × 0.12 m: propellers and arms do not touch anything. It does not copy
a real drone.

### Simulator environment audit

Gazebo and the Python models must agree on the world around the robot. Measured
on 2026-10-21 (gz-sim 8.15); `test_gazebo_environment_matches_python_models`
checks it again.

| | Gazebo | Python | Agree? |
| --- | --- | --- | --- |
| Gravity | 9.81 m/s² | 9.81 m/s² | Yes. The real value at this place is 9.80 |
| Place | 40.4168° N, 3.7038° W, 650 m high | the same | Yes |
| GPS | Position plus 650 m | `core/geodesy.py` | To 1 mm, up to 28 km away |
| Barometer | Standard atmosphere | `sensors/barometer.py` | To 0.001 Pa |
| Magnetic field | 25.6 µT north, 37.2 µT down, from an internal table | 45.1 µT, 55.4° down | Yes. The real field points 1° more to the east |
| Air density | Not used | 1.095 kg/m³, for 650 m and 25 °C | – ([details](3_configuration.md#aerodynamics-aerodynamics)) |
| Temperature | 10.8 °C, only for the barometer | 25 °C, for battery, IMU, and air density | No, but it does not change the pressure |
| Friction and bounce | Gazebo's defaults: friction 1, no bounce, rigid | – | Not tuned: landings and sliding are only roughly right |
| Physics engine | DART, with fixed settings in the world file | – | – |

**Uneven sensor timing.** Gazebo can fire a sensor only at a physics step. A
200 Hz IMU needs a reading every 5 ms, but the steps are 2 ms, so the gaps are 4
and 6 ms in turn. The average is right. Runs print a warning and list it in
`sample_timing_warnings`. Use the time of each reading, not a fixed `dt`.

## Mission lifecycle

A run goes through these steps:

1. Read the settings and check them.
2. Write the world file (`world.sdf`). `--generate-only` stops here, and `--edit`
   opens the world without flying.
3. Build the parts of the mission: sensors, motors, your algorithms, scoring.
4. Start Gazebo. Each run has its own private connection, so several runs at once
   do not disturb each other.
5. Repeat until the time is over: take the next message and handle it.
6. Stop the motors and Gazebo, and write the results.

**One message at a time.** Everything in step 5 runs in a fixed order, in one
thread:

| Message | What happens |
| --- | --- |
| Any sensor | Add errors and faults → record → give it to your estimator |
| True position ("odometry") | Move payload and obstacles, compute air and wing forces, score, then run the controller |
| Contact | Tell the health check |

The fixed order makes runs repeatable. A full queue (4,000 messages) drops new
messages and counts them.

The run stops with an error if no position arrives for 30 s (1 s in rotor-thrust
mode), or if a sensor that is switched on never sends anything. A collision never
stops a run; it is reported by the health check.

**In the code:** `experiments/multirotor/mission_run.py` lists the steps,
`mission_parts.py` builds the parts, and `mission_loop.py` repeats step 5. To add
a part, write one small `_build_...` function in `mission_parts.py` and add its
result to `MissionParts`. Wheeled robots follow the same layout (`wheeled_run.py`,
`wheeled_parts.py`, `wheeled_mission.py`).

### Stopping and cleanup

| Event | What happens |
| --- | --- |
| Ctrl-C (or SIGTERM) | Results are saved and Gazebo is stopped. Exit code 130 (143). Pressing it twice does no harm |
| The run fails | The error, the results folder, and the health verdict are printed. Exit code 1 |
| Wrong options or settings | A usage message. Exit code 2 |
| Python is killed | Gazebo stops too, but nothing is saved (Linux only) |
| Gazebo does not stop within 10 s | It is killed |
| Gazebo stops by itself | The run fails at once and names `gazebo.log` |

## Ground start and take-off

By default the drone starts in the air at `simulation.spawn_position_m`, with its
motors still. So it first drops a little: up to 0.65 m for the heaviest drone.

With `simulation.start_on_ground: true` (`configs/scenarios/ground_start.json`) it
starts on the ground and takes off by itself. It climbs at
`pilot.takeoff_climb_mps` to `pilot.takeoff_altitude_m`, and then your commands or
mission begin. Take-off takes about 1.2 s and overshoots by at most 4 cm.
`summary.json` shows when it was complete (`takeoff`).

There is no landing gear: the body box touches the ground.

## Odometry start-up correction

Gazebo reports nonsense speeds during the first 20 ms: a drone standing still
seemed to move at 500 m/s. RobotLab therefore computes the speed from the
positions during the first 25 ms. `summary.json` counts these samples in
`odometry_startup_corrections`. This is normal.

## Real-time loop timing

In real time, Gazebo does not wait for Python. If Python is too slow, messages
pile up and the controller sees old data. If the data is more than 0.25 s old, a
rotor-thrust flight stops with "Stale odometry in rotor-control queue".

`summary.json.loop_timing` shows how well Python kept up:

| Field | Meaning |
| --- | --- |
| `load` | Python's working time per simulated second. **Keep it well below 1.** Example: 0.57 means Python was busy 57 % of the time |
| `odometry_queue_age_ms` | How long messages waited. `late` counts those over 50 ms |
| `per_kind` | Time per kind of message, to find what is slow |

If your computer is too slow, use lockstep, or less demanding settings.
`tests/integration/test_gazebo_realtime.py` checks your computer with a 250 Hz
flight.

## Lockstep simulation

| | Real time (default for drones) | Lockstep |
| --- | --- | --- |
| Gazebo | Runs on its own clock | **Waits for Python** at every step |
| Speed | 1 second per second | As fast as your computer can |
| Same command twice | Slightly different flights | **The same flight** |
| Python's computing time | Delays the controller | Has no effect |
| Keyboard | Yes | No (wheeled robots: yes) |

**Use lockstep for everything you want to compare or repeat.** Add
`--drone configs/control/lockstep.json`. Wheeled robots always use it, because
Python computes their wheel forces.

How it works, for every period:

1. Python tells Gazebo to run a few physics steps.
2. Gazebo sends the sensor readings and the new position.
3. Python waits until everything that is due has arrived, and handles it in order
   of time.
4. Python sends the motor commands, and starts again.

Rules: a period must be at least two physics steps, and rotor-thrust mode needs
`control.publish_on_send`. Not possible with `--keyboard` (for drones), `--world`,
or `--edit`.

**The plugin.** On a busy computer Gazebo could start a step before it had read
your command. A small Gazebo plugin prevents that. Build it once with
`robotlab-build-plugins`.

| `simulation.lockstep_barrier` | Meaning |
| --- | --- |
| `auto` (default) | Use the plugin if it is built |
| `plugin` | Use the plugin, or stop with an error |
| `service` | Don't use it. Under heavy load, runs may differ |

**What stays random:**

- Camera, lidar, and distance sensor pictures: the graphics card decides exactly
  when they are made. The flight itself is repeatable as long as you don't steer
  on them.
- Collisions: runs differ from the moment of contact.
- Gazebo's own [sensor noise](3_configuration.md#sensor-noise-and-bias).

**When something is slow or missing.** If a sensor reading does not come within
5 s, the run goes on without it. That is counted in `barrier_timeouts`, the health
check warns, and the run is not repeatable. After three in a row the run stops and
names the silent sensor. `lost_replies` and `regrants` in `summary.json` are
harmless.

For the details, see `simulation/gazebo/stepping.py` and `ingress.py`.
`ROBOTLAB_LOCKSTEP_DEBUG=1` makes the plugin write what it does to `gazebo.log`.

## Sensors

| Data | Default rate | Topic | Rerun view |
| --- | --- | --- | --- |
| Ground-truth odometry | 50 Hz | `/robotlab/odometry` | Pose, path, tracking error |
| IMU | 200 Hz | `/robotlab/imu` | Acceleration and angular-rate plots |
| GPS/NavSat | 10 Hz | `/robotlab/gps` | Latitude, longitude, altitude plots |
| Barometer (optional) | 50 Hz | `/robotlab/baro` | Pressure (Pa) and pressure altitude (m above sea level) |
| Magnetometer (optional) | 50 Hz | `/robotlab/magnetometer` | Field (µT, sensor axes) and level-compass yaw |
| Rangefinder (optional, rendered) | 20 Hz | `/robotlab/rangefinder` | Downward range (m) |
| Optical flow (optional, synthetic) | 50 Hz | Python model, no topic | Raw flow (rad/s), distance, validity |
| Battery monitor (optional, synthetic) | 10 Hz | Python model, no topic | Measured voltage, current, remaining % |
| Camera (optional) | 10 Hz | `/robotlab/camera` | 320 × 240 RGB image; pinhole or fisheye, optional blur, rolling shutter, distortion, latency |
| Lidar (optional, rendered) | 10 Hz | `/robotlab/lidar` | 360-ray scan, 0.15–50 m; 2D by default, multi-channel 3D when configured |
| Body contact | Physics-driven | `/robotlab/contacts` | Contact event log |

Good to know:

- **Perfect by default.** Sensors have no noise until you add it
  ([3 Configuration](3_configuration.md#sensor-noise-and-bias)).
- **Position:** the camera sits 0.3 m forward and 0.1 m up, the lidar 0.2 m up, and
  the IMU and GPS in the centre. All can be moved.
- **Camera, lidar, and distance sensor need graphics**, so they are off.
  `--render-sensors` switches the camera and lidar on.
- **The barometer is off** by default. Its height is height above sea level, like
  the GPS.
- **Order of errors:** IMU errors → vibration → IMU faults; GPS errors → wrong
  positions → lost fixes; barometer errors. They are added in Python, so Gazebo's
  own messages stay perfect.

## Viewing

| Window | Shows |
| --- | --- |
| **Gazebo** | The simulated world, live |
| **Rerun** | The recording: path, sensors, and graphs. You can go back in time |

In Rerun, choose the timeline `sim_time`. You see:

- the **blue** drone and path: the truth;
- the **pink** drone and path: your estimate, if there is an estimator;
- an arrow that points forward;
- tabs with graphs, such as **EKF vs truth** and **Rotor thrust targets (N)**.

Open a recording again with `rerun <output>/flight.rrd`. Rerun stays open after a
run; close it yourself.

Good to know:

- Graphs contain every sample, but appear a moment later than the 3D view (0.1 s
  live, 1 s without a window). Paths are redrawn 5 times per simulated second and
  show at most 2,000 points.
- Things you move in Gazebo by hand during a flight do not move in Rerun. Gazebo is
  always right about shapes and collisions.
- `--no-recording` (with `--headless`) writes no `flight.rrd` and no
  `camera-first.png`. All other results are the same, and runs are faster.

**Sensor indicators.** Each sensor has a coloured dot on the drone, and an arrow if
it points somewhere. The tab **Sensor status** shows:

| Graph | Meaning |
| --- | --- |
| `gps_delivered` | 0 when a GPS fix is lost |
| `gps_multipath` | 1 while the GPS gives a wrong position |
| `imu_faults_active` | Number of active IMU faults |
| `rangefinder_valid`, `optical_flow_valid` | 1 when the reading can be used |
| `motor_<i>_thrust_available` | 1 for a healthy motor, 0 for a dead one |

These show the faults that RobotLab *injected*. Your algorithm can't see them.

## Worlds

### JSON scenes

Scenes in `worlds/` contain named static boxes: centre positions and full
x/y/z sizes in metres. Keep sizes positive and names unique; a box resting on
the ground has z = height / 2. Optional `reflectivity` per obstacle and
scene-level `ground_reflectivity` (also used for terrain), in (0, 10], set
the lidar return strength ([lidar realism](3_configuration.md#lidar-realism-sensorslidareffects)).
Optional `magnetic_moment_am2` ([x, y, z], A·m², world axes) makes an
obstacle a magnetic dipole for the magnetometer
([anomalies](3_configuration.md#magnetometer-sensorsmagnetometer)). Visual and collision sizes are generated
together. `worlds/training.json` is the default scene.

**Appearance (for visual estimators).** Flat colours give feature trackers
nothing, so obstacles take an optional `color` (RGB, 0..1) or `texture`,
the scene a `ground_texture`, and `visual_only: true` makes an obstacle a
marking without collision (a floor patch; wheel ray casts ignore it):

```json
{"name": "wall", "position": [0, 5, 2], "size": [20, 0.4, 4],
 "texture": {"pattern": "bricks", "seed": 2, "base": [0.62, 0.42, 0.34]}}
```

`simulation/gazebo/textures.py` generates each texture as a seamless
square tile (PNG) in `<output>/textures/<name>/` and draws the surface with
a box mesh whose texture coordinates are metres / `tile_m` on every face,
so the density is uniform and only the tile repeats; collision stays a
plain box. Patterns: `speckle` (multi-octave noise and 5–30 cm blobs,
feature-rich at every scale), `bricks` (0.4 × 0.2 m blocks, repetitive),
`checker` (1 m squares). Keys: `pattern`, `seed`, `tile_m` (8 m),
`pixels_per_m` (64), `contrast` (0..1), `base` RGB. Rerun shows the
textured obstacles too (`visualization/obj_mesh.py`: each face as its own
mesh with the tile pre-repeated over it, so it does not depend on the
viewer repeating textures); the ground stays the view's line grid, as for
every scene. Verified in Gazebo: the first camera frame in
`worlds/textured_yard.json` has a median 8 × 8-pixel ground texture of 2.9
grey levels, against 0.3 in the training world.

`worlds/textured_yard.json` (drone and ground vehicles) is a 40 × 30 m
yard with textured ground, walls, crates, pillars, and a checker shelf,
and a 110 m corridor (3 m wide, through the east wall) with plain uniform
walls and floor: feature-poor for cameras, and from its middle a
horizontal lidar within 50 m sees only the two parallel walls, so
position along the corridor is unobservable to it.

### Editing and saved worlds

```bash
robotlab --edit --render-sensors --output outputs/editor
```

1. Insert shapes with Gazebo's toolbar and place them with the translate and
   rotate tools. Inserted shapes may be dynamic; set them static in SDF for
   immovable obstacles. For exact sizes, edit the JSON scene or saved SDF.
2. Save while paused at the initial state via the file menu **Save world**,
   e.g. `worlds/my-world.sdf` (not "Save GUI configuration").
3. Fly it with `--world worlds/my-world.sdf`.

Keep the world named `robotlab`, the drone named `drone`, and its plugins and
topics intact. `--world` uses the SDF without regenerating; `--drone` and
`--keyboard` are rejected with saved worlds. Without `--world`,
each run regenerates `<output>/world.sdf`.

`--world` flies in real time with Gazebo's own flight controller. It rejects
these worlds with an error:

- made for lockstep: the simulation would stand still;
- made with `--control-mode rotor-thrust` or `--keyboard`: they have no
  flight controller, so the drone would fall;
- without a drone, such as a car race.

### Terrain (`terrain` in a scene)

`worlds/hills.json` adds rolling terrain (`simulation/terrain.py`): seeded
Gaussian hills on the ground plane inside a square, with a flat disc around
the origin for spawning.

| Key | Default | Meaning |
| --- | --- | --- |
| `seed` | 0 | Hill placement, heights, widths |
| `size_m` | [60, 60] | Terrain square (m), centred on the origin |
| `resolution_m` | 1.0 | Mesh grid spacing (m) |
| `hills` | 12 | Number of hills |
| `max_height_m` | 3.0 | Maximum height of one hill; overlapping hills add up |
| `hill_radius_m` | [3, 10] | Range of hill widths σ (m) |
| `flat_radius_m` | 5.0 | Flat disc around the origin (blends in over the same distance) |
| `ditches` | [] | Troughs cut into the surface: `[{"points_m": [[x, y], ...], "width_m": w, "depth_m": d}, ...]` |

**Ditches** follow their polylines with a smooth cosine profile, d · ½(1 +
cos(π ρ / (w/2))) deep at lateral distance ρ < w/2. The floor is d deep,
the edges meet the surface without a step, and the steepest wall slope is
π d / w. Where ditches overlap, the deepest wins. The flat spawn disc does
not apply to them, and the whole trough must lie inside the terrain
square. Ditches go below z = 0, so with ditches the flat ground becomes a
frame of four boxes around the terrain square (without them the world is
unchanged). Use a `resolution_m` of about w/10 so Gazebo's mesh follows
the profile. `worlds/ditch_field.json` has three ditches, 0.25–0.5 m deep
with walls up to 28°. Verified in lockstep (2026-10-22): the rover (on
the example controller with `speed_gain_per_s` 10) and the tractor cross
both x-axis ditches on their wheels. Limitation: a much steeper ditch
(0.6 m deep and 2 m wide, 54° walls) made the rover nose-dive at 2.3 m/s,
and Gazebo's box-on-mesh contact then threw it 2 m into the air instead
of stopping it. Keep walls below about 30° for small vehicles at speed.
The health verdict flags such impacts (`hard_impact`).

The same height function generates the triangle mesh Gazebo uses for
collision and visuals (`terrain.obj` next to `world.sdf`, with vertex normals,
which Gazebo's DART collision requires; without them it crashes), Rerun's
terrain mesh, and the ground used by optical flow, ground effect, and ground
start. Take-off altitude is measured above the take-off point. Verified in
lockstep: a drone started on a hillside rested exactly on the surface and
took off 1 m above it; flying over the hills, Gazebo's rangefinder (mesh) and
the optical-flow distance (Python terrain) agreed within 1.1 cm over 250
samples. Moving or static obstacles under the vehicle are still ignored by
flow and ground effect.

### Moving obstacles (`moving_obstacles` in a scene)

Boxes that patrol waypoint paths at constant speed, on the ground or flying
(waypoints are full 3D points). `worlds/moving.json` has a ground cart, a
flyer looping a 3D circuit between 2 and 3.5 m, and a crosser that passes
through the default hover point.

```json
{"name": "flyer", "size": [0.5, 0.5, 0.3], "speed_mps": 2.0, "mode": "loop",
 "waypoints": [[-4, -4, 2.0], [4, -4, 3.0], [4, 4, 2.5], [-4, 4, 3.5]]}
```

`mode` is `pingpong` (back and forth) or `loop` (return to the first
waypoint). Each obstacle is a 1000 kg, gravity-free box driven by Gazebo's
VelocityControl system, so sensors see it and collisions are physical (the
drone yields). Python (`simulation/moving_obstacles.py`) commands the path
velocity plus feedback on the measured pose, so obstacles stay on their path
over many laps; path time is absolute simulation time. Verified in lockstep:
path errors 5–10 cm median, 12 cm maximum (Gazebo publishes obstacle poses at
about 12 Hz, so feedback uses slightly old poses); the crosser reached the
hovering drone at 4.97 s, was recorded as a collision, and pushed it 9 m.
Rerun follows moving obstacles. During keyboard flight, key 7 spawns an
extra flying object (see [4 Control](4_control.md#keyboard-effect-toggles)).

### Ground-vehicle worlds

`worlds/race_circuit.json` is a race track for wheeled robots (asphalt,
kerbs, gravel, grass, start grid, `track` for lap timing); with
`worlds/farm_field.json` (tractor) and `worlds/rover_terrain.json` (rover)
see [8 Ground vehicles](8_ground_vehicles.md#worlds).

### Drone race

You against three opponents, three laps through eight gates
(`worlds/drone_race.json` with `configs/scenarios/drone_race.json`):

```bash
robotlab --keyboard --headless --scene worlds/drone_race.json \
  --drone configs/scenarios/drone_race.json --output outputs/drone-race
```

- **Start:** the opponents wait until you move. So click the keyboard window
  first, and take your time.
- **Gates:** fly through them in order. The white gate is the finish line. The
  keyboard window shows your lap, your next gate, and your place.
- **If you miss a gate,** turn round and fly through it. Later gates don't
  count before that.
- **Result:** the ranking is printed at the end, and saved in `summary.json`
  under `race`: lap times, gates passed, and gates missed.

Your drone has its full physics: motors, battery, air drag, and controller.
**Opponents are simpler.** They follow a smooth line through the gates and brake
for curves, but have no motors. They dodge drones in their way, but they don't
fight for a place. If you still touch one, you are thrown aside and it hardly
moves. That is a warning; hitting a gate or the ground fails the run.

You steer with arrow keys and the drone levels itself, so it flies like a fast
camera drone. Real racers fly in *acro* mode, which RobotLab does not have yet
([6 Roadmap](6_roadmap.md#control)).

**Make it easier or harder** in the `race` section of the settings:

| Setting | Meaning |
| --- | --- |
| `laps` | Number of laps (3) |
| `start_distance_m` | How far you move before the race starts (0.5 m) |
| `opponent_rate_hz` | How often opponents are steered (50); must divide `control.odometry_rate_hz` |
| `opponents` | A list, one entry each (below); at most one per start position |

```json
{"name": "blue", "speed_mps": 7.0, "corner_accel_mps2": 6.0,
 "lateral_offset_m": 0.0, "color": [0.1, 0.3, 0.9]}
```

`speed_mps` is the top speed. A higher `corner_accel_mps2` means faster curves.
`lateral_offset_m` flies beside the middle of the gates; up to 0.6 m leaves room
to dodge. Your own top speed is `pilot.forward_mps` (6 m/s).

**Build your own course** with `race` in a scene. The gates are made for you:

```json
"race": {
  "gates": [{"position_m": [12, 0, 2], "yaw_deg": 0, "width_m": 4, "height_m": 3}],
  "grid_m": [[0, 1.5, 1.5]]
}
```

List at least three gates, in order; the last is the finish. `position_m` is the
centre of the opening, and `yaw_deg` the direction to fly through it (0 is east,
90 is north). `grid_m` are the opponents' start positions.

**Race with your own controller:** it gets the gates in `context.course` and the
opponents' true positions in `state.opponents`.

### Obstacle circuit

`worlds/circuit.json` is a 60 × 40 m arena with walls at x = −10/50 m and
y = −10/30 m, inside the 100 × 100 m ground plane. The drone starts at
(0, 0, 1) m in an open launch area.

![Top-down circuit map](circuit.svg)

The suggested lap goes east along the southern lane, north along the eastern
lane, west along the northern lane, and south back to launch.

| Gate | Centre x, y (m) | Travel direction | Suggested crossing z (m) |
| --- | --- | --- | --- |
| G1 | 8, 0 | East (+x) | 1.8 |
| G2 | 20, 0 | East (+x) | 2.2 |
| G3 | 34, 8 | North (+y) | 1.8 |
| G4 | 34, 20 | North (+y) | 1.8 |
| G5 | 20, 24 | West (−x) | 1.8 |
| G6 | 4, 24 | West (−x) | 1.8 |
| G7 | −4, 12 | South (−y) | 1.8 |

Each gate has 4 m clear width and 3 m clear height (two posts and a lintel).
G2 has a 0.8 m sill, so its opening spans z = 0.8–3.8 m. After G2, three
3.5 m slalom pillars near x = 26, 29, 32 m; a 1 m hurdle crosses the eastern
lane at y = 14 m; staggered 2 m walls sit near x = 13 and 10 m on the
northern lane; a walled central island has towers up to 5 m. Boundary walls
are 2 m high and the arena is open overhead. Allow clearance for the whole
vehicle, not just its centre.

`--target` flies in a straight line, so use it only for the first gate. For a whole
lap, use the mission `configs/missions/circuit_lap.json`
([command](11_commands.md#fly-a-drone)). If you change the layout, update
`circuit.svg` too.

```bash
robotlab --scene worlds/circuit.json --target 11 0 1.8 --duration 20 --render-sensors --output outputs/circuit-g1
robotlab --headless --target 8 0 1 --duration 10 --output outputs/collision   # deliberately hit the training wall
```

## Run artifacts

| File | Contents |
| --- | --- |
| `world.sdf` | Generated world (generated runs only) |
| `drone-resolved.json` | All resolved settings, derived mass/weight/thrust limit, SHA-256 hash |
| `flight.rrd` | Rerun recording with simulation timestamps |
| `telemetry.jsonl` | Ground-truth poses |
| `commands.jsonl` | Rotor-control records: requested thrusts, motor-speed targets, setpoints, saturation, command IDs, accepted thrusts, expiry, tick/state/release times |
| `command-events.jsonl` | Command publication, supersession, expiry, stop, and failure events |
| `estimates.jsonl` | Estimator plug-in state, covariance, and provenance |
| `observers/<name>/estimates.jsonl`, `comparison.md` | Observer estimators' estimates and the primary-vs-observers table (`algorithms.observers`, [7 Experiments](7_experiments.md#observer-estimators)) |
| `wind-commands.jsonl` | Published dynamic wind targets (random/scheduled wind) |
| `replay.jsonl` | Bus deliveries and truth for `robotlab-replay` (`algorithms.record_bus`) |
| `algorithm-debug.jsonl` | Plug-in debug series (`context.log`), only when a plug-in logs |
| `camera-first.png` | First camera frame (rendered runs) |
| `summary.json` | Lockstep `message_ordering`, health verdict and findings ([7 Experiments](7_experiments.md#run-health-verdict-health)), completion, exit reason, message counts, drops, contacts, final position, control mode and state source, config hash, timing, `control_timing` and `loop_timing` ([Real-time loop timing](#real-time-loop-timing)), `sample_timing_warnings` ([audit](#simulator-environment-audit)), EKF/dropout/vibration/sensor-error/fault diagnostics |
| `gazebo.log` | Gazebo process output |

**Before you trust a result,** look in `summary.json`: is `health` `ok`, is
`completed` true, and is nothing `dropped`?

Use a new output folder for every run. Otherwise old files can stay between the new
ones.
