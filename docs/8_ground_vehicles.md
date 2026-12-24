# 8. Ground vehicles: rover, car, tractor

RobotLab has three robots on wheels. Most things work as for drones: sensors, estimators,
scores, and result files. This guide explains what is different.

| `--robot` | Vehicle | Steering | Drive |
| --- | --- | --- | --- |
| `rover` | 50 kg research rover, 0.9 × 0.5 m body | skid (left/right torque) | 4 wheels, 30 N·m, 150 W each, ~1.1 m/s |
| `car` | 700 kg single-seater race car, slicks, wings | Ackermann (front) | rear wheels, 105 kW each, drag-limited ~72 m/s |
| `tractor` | 3500 kg electric tractor modelled on published Voltrac Thor figures | four-wheel (front, coordinated, crab) | 4 wheel motors, 28 kW each, 40 km/h |

These are plausible textbook models, not copies of real machines. The tractor uses published
sizes, mass, and motor power; its centre of mass, tyres, and suspension are assumptions.

## Running

```bash
# Drive with the keyboard (Rerun opens; arrows drive, Esc ends)
robotlab --robot car --keyboard --headless --scene worlds/airfield.json --output outputs/car
robotlab --robot rover --keyboard --headless --scene worlds/hills.json --output outputs/rover
robotlab --robot tractor --keyboard --headless --output outputs/tractor

# Your controller (see "Controllers"); here the example at a 10 m/s cruise
robotlab --robot car --headless --config my_controller.json --duration 20 --output outputs/car-auto

# Race: you drive the car on the circuit against three opponents
robotlab --robot car --keyboard --headless --scene worlds/race_circuit.json \
  --config configs/scenarios/race_opponents.json --output outputs/race

# Tractor on the farm: plough (H lowers/raises it, RTK GPS) or towing a trailer
robotlab --keyboard --headless --scene worlds/farm_field.json \
  --config configs/scenarios/field_plough.json --output outputs/plough
robotlab --keyboard --headless --scene worlds/farm_field.json \
  --config configs/scenarios/tractor_trailer.json --output outputs/trailer

# Rover off-road (bumps, slopes, sand, gravel and mud patches)
robotlab --robot rover --keyboard --headless --scene worlds/rover_terrain.json --output outputs/rover-terrain
```

Good to know:

- Without a keyboard or controller the vehicle stays parked.
- Wheeled robots always run in [lockstep](2_simulation.md#lockstep-simulation), because Python
  computes the wheel forces, 250 times per second. Runs are therefore repeatable.
- They run at normal speed, so that you can drive. To run as fast as possible, set
  `simulation.real_time_factor` to 0. `summary.json.real_time` shows the speed reached.
- Not possible: saved worlds (`--world`), missions (use a [route](#routes-randomization-and-batch-runs)),
  payload, wind, battery, wings, optical flow, and airspeed.

### Keyboard

| Key | Action |
| --- | --- |
| ↑ | Throttle (ramps up while held) |
| ↓ | Brake while moving forward faster than 0.5 m/s, else reverse |
| ←/→ | Steer (rover: turn on the spot); returns to centre on release |
| Space | Full brake |
| 1 / 2 / 3 | Tractor steering: front / coordinated (front and rear opposite) / crab |
| H | Tractor implement down / up |
| Esc | End the run |

How fast throttle and steering follow the keys is set in `ground_vehicle.keyboard`
(`throttle_rate_per_s`, `steer_rate_per_s`). `max_speed_mps` limits the speed; 0 means no limit.

## Vehicle model

Gazebo moves the body. **Python computes the wheels** (`simulation/wheeled/`) and tells Gazebo the
total force. Gazebo's wheels are only pictures: they don't turn. Rerun shows the real ones.

For every wheel, 250 times per second:

1. **Suspension:** how far is the spring compressed? That gives the load on the wheel. The ground is
   found by looking straight down from the wheel (`ground.py`).
2. **Tyre:** how much does it slip? That gives the grip, forward and sideways together, up to
   friction × load. The model is a simplified Magic Formula (Pacejka 2012), with a small delay
   before the force builds up (`tyre.py`).
3. **Wheel speed:** motor torque minus ground force, brakes, and rolling resistance.
4. **Limits** of motor torque, power, brakes, and steering speed (`actuators.py`).
5. **Air** (car): drag slows it down, and downforce presses it onto the road.

A braked vehicle holds on a slope. Wheels can also hit walls, and the body can touch the ground, which
the health check reports.

**Limits of the model:**

- A wheel can't climb a step: the side of a box is a wall.
- Moving obstacles don't carry wheels.
- On hills, the wheels see the exact surface and the body sees a mesh of triangles, so they differ
  slightly.

## Configuration

| Key | Meaning |
| --- | --- |
| `robot.kind` | `multirotor` (default), `rover`, `car`, `tractor` |
| `ground_vehicle.model_name` | Gazebo model name; "" uses the kind |
| `ground_vehicle.steering_layout` | `skid`, `ackermann`, `four_wheel` (keyboard mapping and validation) |
| `ground_vehicle.chassis` | `mass_kg`, `inertia_kg_m2`, `collision_size_m`, `collision_offset_m` (box centre from the centre of mass) |
| `ground_vehicle.wheels` | list of `name`, `position_m` (hub at full droop, body axes from the centre of mass), `steered`, `driven`, `braked`; the order is the command order |
| `ground_vehicle.wheel` | `width_m`, `inertia_kg_m2` (spin) |
| `ground_vehicle.tyre` | `radius_m`; `longitudinal`/`lateral`: `friction`, `b`, `c`, `e`, `relaxation_length_m`; `rolling_resistance`, `low_speed_mps`, `low_speed_damping_n_s_per_m` |
| `ground_vehicle.suspension` | `stiffness_n_per_m`, `damping_n_s_per_m`, `travel_m`, `bump_stiffness_n_per_m` (per wheel) |
| `ground_vehicle.drive` | per wheel: `max_torque_nm`, `max_power_w`, `max_wheel_speed_rad_s`, `max_brake_torque_nm` |
| `ground_vehicle.steering` | `max_angle_rad`, `max_rate_rad_s` |
| `ground_vehicle.aero` | `drag_area_m2`, `downforce_area_m2`, `downforce_front_fraction` |
| `ground_vehicle.spawn_yaw_deg`, `spawn_index` | start heading without scene spawn points; grid slot with them |
| `ground_vehicle.substeps` | tyre and wheel-spin integration substeps per period |
| `ground_vehicle.keyboard` | keyboard ramps and speed limit (above) |
| `ground_vehicle.randomization` | `enabled`, `seed`, `mass_fraction_std`, `inertia_fraction_std`, `center_of_mass_std_m`, `tyre_friction_fraction_std`, `drive_torque_fraction_std` (below) |
| `ground_vehicle.route` | `waypoints_m`, `width_m` (below) |
| `sensors.wheel_encoders` | `enabled`, `rate_hz`, `counts_per_revolution`, `steering_noise_std_rad`, `seed` |

**Wheel encoders** count small steps of the wheel's rotation, so the speed is not perfectly smooth.
Steering sensors have a little noise.

- Your controller gets the newest reading.
- Your estimator gets every reading as `wheel_encoders`. In a filter, either let the encoders drive it
  (`predict_wheel_encoders`), or correct an IMU filter with them (`update_wheel_encoders`). Both are
  explained in [5 Estimation](5_estimation.md#writing-your-own-filter).
- If you switch the encoders off, the controller gets the true speeds, and estimators get nothing.

Scene keys for wheeled robots (ignored by multirotors):

- `spawn_points`: `[{"position_m": [x, y], "yaw_deg": ψ}, ...]`, e.g. a race
  grid; the ego vehicle takes `ground_vehicle.spawn_index`;
- `ground_surface`: `{"name", "friction_scale", "rolling_resistance_scale"}`
  outside every zone (default 1, 1);
- `surfaces`: zones, later ones override earlier ones; `"shape":
  "rectangle"` with `center_m`, `size_m`, `yaw_deg`, or `"shape": "strip"`
  with `points_m`, `width_m`, `closed` (a road or track centreline). Named
  surfaces (`asphalt`, `gravel`, `grass`, `mud`, `soil`, `sand`, `ice`,
  `snow`, `kerb`) get matching colours in Gazebo (one flat mesh per zone;
  flat ground only) and Rerun. Zones are rasterized at 0.25 m for the wheel
  lookups, so a boundary is resolved to within 0.18 m;
- `track`: `{"centreline_m": [[x, y], ...], "width_m": w, "closed": true}`,
  a race track (`core/track.py`): lap timing, track limits, and map
  knowledge for controllers (`context.track`).

## Worlds

| Scene | For | Contents |
| --- | --- | --- |
| `worlds/race_circuit.json` | car | 1.23 km circuit, kerbs, gravel traps, grass, grid, `track` (below) |
| `worlds/farm_field.json` | tractor | concrete yard, gravel farm track, 160 × 100 m soil field with crop rows on its south half, grass headlands, barn, shed, silo, trees; flat |
| `worlds/ditch_field.json` | rover, tractor | flat grass with three ditches (0.25 m and 0.5 m deep across the x axis, a 0.4 m diagonal channel); see [terrain ditches](2_simulation.md#terrain-terrain-in-a-scene) |
| `worlds/textured_yard.json` | any | textured yard and a 110 m plain corridor for visual and lidar odometry ([appearance](2_simulation.md#json-scenes)) |
| `worlds/rover_terrain.json` | rover | seeded height field (140 overlapping bumps and slopes up to about 2.5 m; median slope 6°, 95th percentile 13°), sand, gravel and mud patches, boulders seated on the terrain; flat start disc |

Stay on the hills: at the edge of the 60 m square there is a step down.

## Tractor implement and trailer

The tractor has one hitch: use either the plough or the trailer.

### Plough (`ground_vehicle.implement`)

Lowered into the soil, the plough pulls back. The force grows with width, depth, and speed (standard
ASABE D497.7). **Example:** at 0.20 m depth the tractor pulls against 21.5 kN and slows to 2.15 m/s,
with slipping wheels.

- **H** raises and lowers it. A controller can define `implement_lowered()` instead.
- `type` is `moldboard_plough`, or `custom` with your own `draft_a`, `draft_b`, `draft_c`, and
  `texture_factor`. `texture` is `fine`, `medium`, or `coarse` soil.
- Other settings: `enabled`, `width_m`, `working_depth_m`, `mass_kg`, `size_m`, `hitch_position_m`,
  `lift_travel_m`, `lift_rate_mps`, `start_lowered`.
- `summary.json.implement` shows the area worked, the energy, and the largest force.
- Up and down forces from the soil are not simulated.

### Trailer (`ground_vehicle.trailer`)

A 1500 kg trailer that swings left and right, and up and down, at the hitch. It has its own wheels and
brakes with the tractor.

- If it swings beyond 90 % of its limit, the health check warns: `jackknife`.
- Settings: `enabled`, `mass_kg`, `inertia_kg_m2`, `size_m`, `hitch_position_m`, `drawbar_m`,
  `cg_below_hitch_m`, `wheel_radius_m`, `wheels`, `max_brake_torque_nm`, `yaw_limit_deg`,
  `pitch_limit_deg`.
- `summary.json.trailer` shows the largest angle.
- The trailer can't tip over sideways on its own: it always leans with the tractor.

## Race circuit and opponents

`worlds/race_circuit.json` is a 1.23 km closed circuit: 12 m asphalt
(friction scale 1), kerbs on the corners, three gravel traps (0.45, high
rolling resistance), grass run-off (0.5), a pit building and grandstand,
and a six-slot grid behind the start/finish line (centreline point 0).

`ground_vehicle.opponents` adds up to seven cars of the ego's kind on the
next grid slots:

| Key | Meaning |
| --- | --- |
| `count` | number of opponents (0: none) |
| `mode` | `kinematic` (default): cheap moving obstacles; `dynamic`: full wheel model |
| `update_rate_hz` | kinematic: odometry and command rate (default 50; must divide `control.odometry_rate_hz`) |
| `controller` | their controller (`package.module:Class` or an alias); default `track_follower` (the only one in kinematic mode) |
| `controller_options` | options for every opponent |
| `per_opponent_options` | list of option dicts merged per opponent (first opponent first) |

`configs/scenarios/race_opponents.json` has three opponents with different speeds and lines. Your
controller sees where they are in `state.opponents`: the true positions, because there is no perception
yet. Touching one gives a warning; hitting one hard fails the run.

| | `kinematic` (default) | `dynamic` |
| --- | --- | --- |
| What they are | Boxes that move along the track | Complete cars with tyres |
| Their controller | `track_follower` only | Any |
| If you hit them | They hardly move | They are pushed, like a real car |
| Speed of a race with 3 (1.0 = real time) | 1.25× | 0.90× |

**Track follower** (`control/track_follower.py`) drives the opponents, and can drive your car too
(`algorithms.controller: "track_follower"`). It steers towards a point ahead on the track and slows down
for curves. It is a simple driver, not a fast one. Options: `lateral_offset_m`, `lookahead_s`,
`min_lookahead_m`, `preview_m`, `grip_fraction`, `max_speed_mps`, `speed_gain_per_s`.

**Lap times** start when you first cross the start line. `summary.json.track` shows your laps, the best
one, and when you left the track (all wheels outside); `opponents[].track` shows theirs. Leaving the track
gives the warning `off_track`.

## Routes, randomization, and batch runs

**Routes.** `ground_vehicle.route.waypoints_m` is a list of points to drive along:
`[[0, 0], [30, 0], [30, 20]]`. It replaces the race track as `context.track`, so `track_follower` and your
controller can follow it. `width_m` is the width of the road. If the last point equals the first, it is a
loop. `summary.json.track` shows how far you got, and how far you were from the line. Example:
`configs/scenarios/route_airfield.json`, a 313 m loop.

**Randomization.** `ground_vehicle.randomization` makes each vehicle slightly different: mass, centre of
mass, grip, and motor torque. Your algorithms only know the original one (`context.wheeled`), as in real
life. `summary.json.randomization` shows the differences. Example: `configs/vehicles/randomized_wheeled.json`.

**Batch runs.** Put `"robot": "car"` (or `rover`, `tractor`) in an experiment file
([7 Experiments](7_experiments.md#batch-experiments-and-baselines)). Example:
`configs/experiments/wheeled_route_randomized.json` drives the loop with four different cars. Result: best
lap 42.78 ± 0.18 s, on average 0.35 m from the line.

## Controllers

A controller is a class with one method: `update(state, request, dt_s)`. It returns the torque, brake, and
steering angle of every wheel (`WheelCommands`). It is called 125 times per second.

| You get | Contents |
| --- | --- |
| `context.wheeled` | The vehicle: wheel positions and order, tyre size, limits |
| `context.track` | The race track or route, or None |
| `state` | Position, speed, and attitude; the newest wheel encoder reading; `state.opponents` |
| `request` | What the driver wants (throttle, brake, steering), with `--keyboard`. So you can write a driver aid |

- Select it with `algorithms.controller`: `"mypkg.module:MyClass"`, or `keyboard`, `example`, or
  `track_follower`.
- Asking for too much is allowed: it is limited and counted in `limited_commands`. Nonsense raises an error,
  for example a wrong number of wheels, or torque on a wheel without a motor.

Start from `control/examples/speed_yaw_wheeled_controller.py` (speed and yaw-rate P control) and
check a controller without Gazebo:

```python
from robotlab.testing.plugins import check_wheeled_controller
report = check_wheeled_controller(MyController, {"gain": 1.0}, kind="tractor")
```

**Using a model:** LQR and MPC need formulas for how the car moves.
[12 Dynamics models](12_dynamics.md#the-car-model) has them, with their derivatives.

**Testing filters without driving again:** record a drive with
`--config configs/algorithms/record_replay.json`, then use
[`robotlab-replay`](7_experiments.md#offline-replay).

**Comparing drives:** [`robotlab-plot`](7_experiments.md#comparing-flights-in-a-picture) shows the path,
the distance from the line, speed, and steering.

## Outputs

Besides the shared artifacts ([2 Simulation](2_simulation.md#run-artifacts)):

| File | Contents |
| --- | --- |
| `commands.jsonl` | per control tick: accepted drive/brake/steer, `limited` wheels, requested values when they differ, driver input |
| `wheels.jsonl` | 50 Hz: per wheel contact, compression, normal load, longitudinal/lateral force, slip ratio and angle, speed, steering angle, delivered torque, friction scale; the chassis wrench |
| `track.json` | The race track or route: its line, width, and whether it is a loop |
| `summary.json` | `robot`, `control_ticks`, `limited_commands`, `wrench_messages`, `max_speed_mps`, `wheel_encoders`, and the shared entries |

Rerun shows the live wheels, surface zones, and the tabs Vehicle, Wheels,
Driver input, and Wheel commands. The health verdict treats the vehicle's
own collisions as its own, and body-on-ground contact as
`chassis_ground_contact` (warning; bottoming out or rollover).

## Tested behaviour

`tests/integration/test_gazebo_wheeled.py` (needs `ROBOTLAB_TEST_GAZEBO=1`) checks among others:

- the car drives 48.59 m in 6 s, within 0.1 m of a separate calculation without Gazebo;
- the parked height of all three vehicles;
- repeated runs are identical, also with opponents;
- driving with the keyboard runs at normal speed.
