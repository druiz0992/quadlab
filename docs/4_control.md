# 4. Flight control

A **controller** decides what the motors do. This guide covers drones and the
quadplane:

- flying with the built-in controllers;
- writing your own;
- testing it with realistic delays.

Cars, rovers, and tractors are in
[8 Ground vehicles](8_ground_vehicles.md#controllers), and two-legged robots in
[9 Bipeds](9_bipeds.md#controllers).

## Two ways to fly

| `--control-mode` | Who flies the drone | Python sends |
| --- | --- | --- |
| `velocity` (default) | Gazebo's own controller | A speed towards `--target` |
| `rotor-thrust`, also with `--keyboard` | **A Python controller** | The thrust of each rotor (N) |

Use `rotor-thrust` to work on controllers. Without a keyboard or a mission, the
drone holds its start position.

By default controllers get the drone's **true** position. To fly on an estimate
instead, see [5 Estimation](5_estimation.md#flying-on-the-estimate).
`summary.json` records which one was used.

**Velocity mode** (`control/waypoint.py`) flies straight at the target: speed =
0.8 × distance, at most 1 m/s. It does not avoid obstacles.

## Writing your own controller

A controller is a class with two methods, because drones are controlled in two
layers:

1. **Position loop** (`update_position`): where am I, and where should I be?
   To go forward, a drone must tilt forward. So this loop decides the tilt and
   the total thrust.
2. **Attitude loop** (`update_attitude`): how am I tilted, and how should I be?
   It decides the thrust of each rotor. It must run fast.

Start from `control/examples/cascaded_pd_rotor_controller.py`, and select your
class like this:

```json
{"algorithms": {"controller": "mypkg.my_controller:MyController",
                "controller_options": {"my_gain": 1.5}}}
```

The exact rules are in
[7 Experiments](7_experiments.md#algorithm-plug-ins-algorithms). Check your
class with `robotlab.testing.plugins.check_controller`, then fly a scored
mission:

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/missions/square.json --drone my_controller.json \
  --drone configs/control/lockstep.json --duration 45 --output outputs/my-controller
```

`metrics.json` shows how closely the drone followed the path, and
[`robotlab-plot`](7_experiments.md#comparing-flights-in-a-picture) shows *when* it did not. To compare with
the built-in controller on several drones, see
`configs/experiments/controllers_square.json`.

Something goes wrong? See [13 My algorithm doesn't work](13_debugging.md).

### Replacing only one part

You don't have to write a whole controller. The built-in one is made of three
parts, and you can replace any of them:

| Part | Question it answers | Returns |
| --- | --- | --- |
| `position_loop` | Where should I be? | Wanted attitude and push (`AttitudeSetpoint`) |
| `attitude_loop` | How should I be tilted? | Thrust and turning force (`Wrench`) |
| `mixer` | Which rotor gives how much? | Thrust of each rotor, and whether a limit was hit |

Choose the controller `cascaded` and name your part. The others stay built in:

```json
{"algorithms": {"controller": "cascaded",
                "controller_options": {"position_loop": "mypkg.control:MyPositionLoop",
                                       "position_loop_options": {"gain": 1.5}}}}
```

Your part is a class created as `MyPositionLoop(context, options)`. What it must do
is at the top of `control/cascade.py`.

**Example:** `control/examples/integral_position_loop.py` adds an integral term to the
built-in position loop. In a steady 3 m/s wind it follows a square to 0.14 m, instead
of 0.58 m. The attitude loop and the mixer did not change.

To change only the gains, use the `controller` section, or for one part
`"attitude_loop_options": {"attitude_gain": [2, 2, 1]}`.

### Using a model

LQR, MPC, and similar controllers need formulas for how the drone moves.
[12 Dynamics models](12_dynamics.md) gives you a drone model with its derivatives, and
checks your own model against a flight.

### Which rotor is which

The default drone, seen from above (x is forward, y is left):

| Rotor | Position x, y (m) | Turns |
| --- | --- | --- |
| 0 | front left (+0.2, +0.2) | counterclockwise |
| 1 | rear right (−0.2, −0.2) | counterclockwise |
| 2 | front right (+0.2, −0.2) | clockwise |
| 3 | rear left (−0.2, +0.2) | clockwise |

- Hovering takes about 3.777 N per rotor. The most a rotor can give is 8.55 N.
- Thrust is always positive. The turning direction belongs to the drone, not to
  your command.
- Rotor speed = √(thrust / thrust coefficient), at most 1000 rad/s
  (`simulation/gazebo/actuators.py`).
- Real motors need time to speed up, and so do these: the thrust you ask for
  is not there at once.

Other layouts, such as six rotors, are set in `vehicle.rotors`
([3 Configuration](3_configuration.md#vehicle-and-motors)).

## The built-in controller

`control/manual_loops.py` has the three parts that fly the keyboard, hover, and
mission flights:

- **Position loop:** the position and speed errors give a wanted acceleration.
  Together with gravity, that gives the wanted tilt and thrust.
- **Attitude loop:** the tilt error gives the wanted turning force. It is
  divided over the rotors, within their limits (the mixer).

It has no integral term. A constant push, such as steady wind or an off-centre
load, therefore leaves a constant position error
([a remedy](#replacing-only-one-part)). Its gains are in the
`controller` section.

With a battery or ground effect switched on, `simulation/powertrain.py` changes
the motor speeds afterwards. `commands.jsonl` shows the speeds before that
change.

## Keyboard flight

The keys are in the [README](../README.md#keyboard-controls). Releasing them, or
leaving the window, brakes and hovers. Going down stops 0.4 m above the ground;
there is no landing.

### Keyboard effect toggles

Number keys switch problems on and off during the flight. The keyboard window
lists them.

| Key | Effect | Settings (`keyboard_effects`) |
| --- | --- | --- |
| 1 | Motor stop | `motor_stop_rotor` (0) |
| 2 | Damaged propeller | `damaged_rotor` (1), `damaged_thrust_fraction` (0.7) |
| 3 | Wind on or off | Needs a `wind` section in the settings; starts on |
| 4 | No GPS | – |
| 5 | Wrong GPS position | `gps_multipath_offset_enu_m` ([4, −3, 2] m) |
| 6 | Gyro error | `gyro_bias_step_rad_s` ([0, 0, 0.02] rad/s) |
| 7 | An object that circles the drone | `flying_object_size_m` ([0.5, 0.5, 0.3]), `flying_object_radius_m` (3), `flying_object_speed_mps` (2) |
| 8 | Drop the payload, or pick it up when close | Needs `payload.enabled` ([payload](3_configuration.md#payload-payload)) |
| W / S (hold) | Lower / raise the hook | Needs `payload.tether.enabled` |
| 9 | Drain the battery by one step | `battery_drain_fraction` (0.1); needs `battery.enabled` |
| 0 | Fill the battery | Needs `battery.enabled` |
| [ / ] | 10 °C colder / warmer, from −40 to 60 °C | `ambient_step_c` (10); needs battery or IMU temperature effects ([details](3_configuration.md#temperature-effects)) |

Notes:

- Your presses are saved in `effect-toggles.jsonl` and `summary.json`
  (`effect_toggles`), and shown in Rerun on the **Sensor status** tab.
- Filling an empty battery restores power, but the drone falls in the meantime:
  0.83 m in a test with 0.3 s between empty and full.
- Key 7 places the circle around the drone's position at that moment.
- A flight by hand is never the same twice. For repeatable tests, use scheduled
  faults with [lockstep](2_simulation.md#lockstep-simulation).

## Controller timing and latency

On a real drone the attitude loop runs 250 to 1000 times per second and the
position loop 50 to 100 times. The measurements are slightly old, and commands
take a moment to arrive. You can simulate this in the `control` section (only
in rotor-thrust and keyboard mode):

| Setting | Default | Meaning |
| --- | --- | --- |
| `odometry_rate_hz` | 50 | How often the true state arrives. No loop can run faster |
| `control_rate_hz` | 50 | Attitude loop: 10 Hz up to `odometry_rate_hz` |
| `position_rate_hz` | `null` | Position loop. `null` means as often as the attitude loop; otherwise it must divide `control_rate_hz` |
| `state_latency_s` | 0 | How old the measurements are (0 to 0.5 s) |
| `command_latency_s` | 0 | How late the commands arrive (0 to 0.5 s) |
| `publish_on_send` | false | Send each command at once. Needed for loops faster than `publish_rate_hz`, and for lockstep |

`configs/control/control_timing.json` has plausible values: 250 Hz and 50 Hz
loops, 10 ms old measurements, and 8 ms late commands.

**How much delay is too much?** One 20 s hover in gusty wind for each setting:

| Loops and delay | Position error | Tilt | Result |
| --- | --- | --- | --- |
| 50 Hz, no delay | 0.56 m | 2.9° | Stable |
| 250/50 Hz, 10 + 8 ms | 0.56 m | 2.9° | Stable |
| 250/50 Hz, 60 + 60 ms | – | – | **Flipped after 3.5 s and crashed** |

The gains do not adapt when you change the timing.

Details:

- Loops run on a fixed time grid that starts at the first state. If states
  arrive late, only the newest is used, and the others count as `missed_ticks`.
- Delays are rounded up to the next state. **Example:** with a state every
  4 ms, a delay of 10 ms becomes 12 ms.
- At the start there is no old state yet, so the first one is used until the
  delay has passed (`"warmup": true` in `commands.jsonl`).
- Without lockstep, Python's own computing time adds a few milliseconds of
  uncontrolled delay. Use [lockstep](2_simulation.md#lockstep-simulation) for
  exact timing.
- The code is `control/timing.py` and `experiments/multirotor/rotor_loop.py`.

### How old is the data?

A controller always acts on the past: a sensor measures, the reading travels,
the filter computes, and the command travels to the motors. You can't remove
this delay, but you should know it and choose it.

**Every delay is 0 unless you set it.** For plausible delays everywhere, add
`configs/scenarios/realistic_delays.json`:

| Part | Delay | Setting |
| --- | --- | --- |
| IMU | 1 ms | `sensor_timing.imu` |
| Barometer, compass, airspeed | 10 ms | `sensor_timing` |
| Distance, optical flow | 20 ms | `sensor_timing` |
| Camera | 30 ms | `sensors.camera.latency_s` |
| Lidar | 50 ms | `sensor_timing.lidar` |
| GPS | 120 ms | `sensor_timing.gps` |
| Command | 4 ms | `control.command_latency_s` |

The loops run at 250 and 50 Hz. These are typical values, not measurements of one
real drone. The motors add their own delay (20 ms up and 30 ms down by default).

When the controller flies on an estimate, `summary.json` tells how old its data was,
under `algorithms`:

| Entry | Meaning |
| --- | --- |
| `estimate_age_ms` | Age of the estimate: `mean` and `max` |
| `gyro_age_ms` | Age of the gyro reading that gives the turn rates |

**Example:** with `realistic_delays.json` both are 3.6 ms on average and 6 ms at
most. The IMU's delay is only 1 ms. The rest is waiting: the IMU measures every
5 ms, and the controller runs every 4 ms.

`state_latency_s` comes on top of these ages. Leave it at 0 when you delay the
sensors, or you count the same delay twice.

## Quadplane baseline autopilot

`control/quadplane.py` (`QuadplaneController`) flies a complete mission with a
quadplane: a drone with wings, four lift rotors, and a pusher propeller. It
takes off like a drone, flies a route like a plane, returns, and lands. It is a
starting point to replace with your own, not a finely tuned autopilot.

`configs/algorithms/quadplane_autopilot.json` flies a 300 m square at 40 m
height.

| Phase | What happens |
| --- | --- |
| `hover` | Climbs above home to `cruise_altitude_m`, then waits `settle_s` |
| `transition` | The pusher speeds up (`transition_thrust_n`) while the lift rotors hold the height, until `transition_airspeed_mps` |
| `cruise` | The lift rotors fade out (`lift_fade_s`), and the wings carry the aircraft along `route_m` for `laps` rounds |
| `back_transition` | Pusher off; it brakes like a drone |
| `return`, `land` | Flies home at cruise height, and descends at `land_speed_mps` |

In cruise:

- **Turns:** L1 guidance (Park, Deyst & How 2004) steers towards a point on the
  route ahead; `l1_period_s` sets how far ahead.
- **Height:** the nose goes up or down with the height error.
- **Speed:** the pusher follows `cruise_airspeed_mps` or `airspeed_schedule`.
- A yaw damper on the rudder stops the tail from swinging.

Good to know:

- `mission.center_m` is home. With `mission.type: none`, home is the start
  position instead, and the flight is different.
- Hover gains come from `controller_options.hover`, because a plug-in can't see
  the `controller` section. The acceleration limit there is 5 m/s². The wing
  already lifts about 42 N during transition, and with the default of 2 m/s²
  the drone could not hold its height.

**Results.** The error counts the distance to the *path* of the current phase
(`tracking_reference`), not to a moving target:

| Phase | Distance from the path |
| --- | --- |
| Hover climb | up to 0.2 m |
| Transition | up to 5 m |
| Cruise | 30 m on average, up to 65 m at the corners |
| Back transition | up to 17 m too high |
| Whole flight | 20.7 m (RMSE) |

The corners are wide because at 22 m/s and 35° of roll the aircraft needs a
circle of 70 m radius to turn. The health check reports `tracking_lost` after
44 s, which is fair for this simple autopilot. `summary.json` lists the phases
under `algorithms.controller_summary`.

## Sending rotor thrusts from code

You only need this to write your own flight program. A controller plug-in just
returns the thrusts.

`RotorThrustControl` (`control/drone.py`) makes sure that only one program
commands the motors, and that old commands expire.

```python
@dataclass(frozen=True)
class RotorThrusts:
    thrust_n: tuple[float, ...]

@dataclass(frozen=True)
class CommandReceipt:
    command_id: int
    submitted_sim_time_ns: int
    expires_sim_time_ns: int
    requested: RotorThrusts
    accepted: RotorThrusts
    motor_speed_targets_rad_s: tuple[float, ...]
    limited_rotor_indices: tuple[int, ...]

class RotorThrustHandle:
    rotors: tuple[RotorSpec, ...]          # fixed, ordered by actuator index
    def send(self, command: RotorThrusts, *, lifetime_sim_s: float,
             bounds: Literal["reject", "clip"] = "reject") -> CommandReceipt: ...
    def stop(self) -> None: ...
```

**Example:**

```python
control = RotorThrustControl(adapter.send)   # adapter: Gazebo actuator adapter
try:
    with control.acquire() as handle:
        control.update_clock(sim_time_ns)    # integer sim ns on every odometry sample
        receipt = handle.send(RotorThrusts((3.777,) * 4), lifetime_sim_s=0.05)
        control.check_health()
        events = control.drain_events()
finally:
    control.close()
```

One command is valid only for a short time. A flight program must keep sending
new ones, update the clock, check the health, and stop Gazebo when something
fails.

### Rules

- **All rotors at once.** One finite, positive number per rotor. Anything else
  is refused.
- **Limits.** `reject` (default) refuses too much or negative thrust. `clip`
  limits it, and the receipt tells you which rotors were limited.
- **One owner.** `acquire()` gives you control. A second caller gets
  `ControlBusy`; the wrong mode gives `ControlModeError`.
- **Expiry.** A command lasts `lifetime_sim_s`, at most 0.1 s by default. After
  that the motors stop. The drone then **falls**: it does not hover or land.
  The same happens if no new command comes for 1 s of real time.
- **Sending.** A background worker repeats the last command 50 times per
  second. With `publish_on_send=True` a new command also goes out at once;
  otherwise it waits up to 20 ms. Repeating does not extend its life. In
  lockstep there is no worker, and the mission repeats commands itself.
- **Pause.** While paused, `send` raises `SimulationPaused`. Afterwards you must
  send a new command. If time runs backwards, control stops with an error.
- **Stop.** `stop()` sets all motors to zero, and may be called twice. If
  sending fails, every later `send` raises an error.
- **Events.** `drain_events()` tells what happened to each command:
  `published`, `superseded` (replaced by a newer one), `expired`, `stopped`,
  or `failed`. It keeps the last 4096 and counts the rest (`dropped_events`).
  `published` means Gazebo got the message, not that the thrust was reached.

## Results and safety stops

A run stops with an error when no state arrives for 1 s, when states are too old
or too far apart (over 0.1 s), or when sending fails. At the end the motors are
always set to zero.

| File | Contents |
| --- | --- |
| `commands.jsonl` | Every command: requested and accepted thrust, motor speeds, setpoints, limits, and times |
| `command-events.jsonl` | What happened to each command |
| `summary.json` | Control mode, state source, `saturated_commands`, `dropped_command_events`, and `control_timing` (rates, delays, missed ticks) |

In Rerun, the **Rotor thrust targets (N)** tab shows what was asked for, not the
force that was reached.

## Tests

Unit tests are in `tests/unit/control/`. They cover rotor order, limits, expiry,
pausing, stopping, delays, and the loop timing.
`tests/integration/test_gazebo_manual.py` flies forward, backward, up, down, and
turns in Gazebo.
