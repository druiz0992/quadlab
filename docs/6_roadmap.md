# 6. Roadmap

What is not done yet, and ideas for later. **Nothing on this page works today.**
What works is described in the other guides.

When something here is finished, describe it in the right guide and remove it
from this page.

## Known problems

| Problem | Notes |
| --- | --- |
| Long drone flights with body drag or wings get slower and slower | Gazebo keeps every force message it ever received. Wheeled robots avoid this by sending one-step impulses; drones should do the same |
| The built-in EKF can get lost after a GPS jump and does not recover ([example](5_estimation.md#measured-behaviour)) | Needs a way to notice and restart. Found with the fault tests |
| The built-in EKF gets lost when the GPS suddenly becomes much more precise | With `gps_rtk_dual_antenna.json` and `noisy.json` it rejects about half of the fixes and is off by metres, also without delays. Found 2026-12-24 |
| The built-in EKF is too sure of itself when the GPS error drifts slowly | It would need to estimate the GPS error too. Found 2026-10-22 |
| Collisions are not exactly repeatable, even in lockstep | Two identical runs differ from the moment of contact. Found 2026-10-22 |
| Gazebo's own sensor noise is different on every run | It has no seed. The Python error models do have one ([noise](3_configuration.md#sensor-noise-and-bias)) |
| `--render-sensors` switches the lidar on after the settings are checked | So the check that weather visibility needs lidar detection is skipped |

## Ideas

### Estimation

- EKF: use the barometer, compass, distance sensor, and optical flow; detect
  faults; handle gaps in the IMU data.
- Follow a drifting compass while flying.
- Calibrate gyro scale errors on a simulated turntable.
- Cameras whose calibration is slightly wrong.
- A page about each sensor's noise, and an optional data sheet per sensor in the
  algorithm context (this changes the settings format, so ask first).

### Control

- Flying on with a dead motor, by giving up yaw.
- An acro controller for flips and rolls, also for real drone racing.
- Damping a swinging payload.
- Quadplane: less overshoot in transition and return, combined height and speed
  control (TECS), and coordinated turns.
- Controllers that use sensors directly, such as distance or lidar: today they get
  only the state.
- Your own mission types: today the list is fixed.
- Checked options for plug-ins: today each plug-in checks its own.

### Drones

- Landing on command, and landing gear.
- Motors that can turn backwards.
- Lift that changes while climbing or descending.
- A cable that can go slack, and a gripper.
- Delivery without help from the simulator: sensors for cable length, cable
  tension, and the hook, and a marker on the payload for a camera.
- Tuned contacts: friction, bounce, and softness.
- Ground effect and optical flow above obstacles.
- Drone race opponents with full physics, for example to race two controllers
  against each other.

### Cars, tractors, and rovers

- Surfaces drawn on hills, steps that a wheel can climb, and embankments.
- More farm tools: chisel plough, harrow, and seeder (ASABE D497 has the
  numbers), vertical soil forces, and power take-off.
- Missions and saved worlds (`--world`) for wheeled robots.

### Two-legged robots

1. A realistic model of the XL330 servo motor. The Microduck walks at only a
   third of the commanded speed, and simple motors are the likely reason.
2. An attitude filter, so it can stand on its sensors alone.
3. The distance sensor and the head camera.
4. A Gymnasium environment for reinforcement learning.

### Sensors and worlds

- Depth, stereo, thermal, and 360° cameras; several cameras at once.
- Lidar through leaves or glass.
- Obstacles that are not boxes.
- Wind that differs from place to place.
- The exact local gravity (9.80 instead of 9.81 m/s²) and compass declination
  (+1° instead of 0°).

### Planning, perception, and learning

The packages `perception`, `planning`, and `rl` are empty. The planned order:

1. avoid obstacles with a local 3D map, made from lidar first and a depth camera
   later;
2. plan a route, and a path along it;
3. decide what to do next;
4. reinforcement learning at any of these levels.

Perception will feed estimation and planning, and estimation will feed planning
and control.

### Speed

| Today, three runs each (1.0 = real time) | Speed |
| --- | --- |
| Race with 3 simple opponents (the default) | 1.25× |
| Race with 3 full-physics opponents | 0.90× |

This is good enough for now. Two larger steps are possible:

- **Run Gazebo inside Python** (`gz.sim8` bindings). Gazebo alone simulates 40 s
  in about 0.5 s, but a full run takes about 10 s. Much of the rest is waiting
  for messages between the two programs. It means rewriting how all sensor data
  and commands are passed, so it only pays off for many full-physics opponents
  or for reinforcement learning.
- **A faster wheel model.** It takes 0.7 ms of every 4 ms. It must give the same
  numbers as today.

### Other

- Keyboard flight in lockstep.
- Fewer places to change when adding a new kind of sensor (about ten today), and one
  shared mission loop for drones and cars.
- Setting values on the command line (`--set key=value`), as `robotlab-replay`
  already can.
- A generated reference of the plug-in classes.
- Exact types for the parts of a mission (`MissionParts`), which are mostly `Any`.

## Design sketch: a Gazebo session

A larger idea: use a simulated drone from your own Python program, without
writing a plug-in. **This code does not run today.**

```python
with GazeboSession.launch(experiment="my_experiment.json",
                          control_mode="rotor_thrust") as sim:
    sim.wait_ready(required=["imu", "gps"], timeout_wall_s=30)
    with sim.sensors.imu.subscribe(capacity=2048, overflow="error") as imu:
        with sim.control.acquire() as control:
            for sample in imu:
                control.send(RotorThrusts(controller.update(sample)), lifetime_sim_s=0.05)
```

The rules it should follow:

- **Start and stop.** Check the settings, make the world, connect, and start
  paused. Run only when everything is ready. Stopping must always clean up, also
  after a failed start, and may be called twice.
- **Sensors.** Every reading has a number, a time, and a frame. Never replace a
  missing simulation time by the clock on the wall. Never invent a covariance or
  a status that Gazebo does not give.
- **Truth is separate** (`sim.truth`), so nobody uses it by accident.
- **Control.** One program at a time commands the motors. Old commands expire.
- **Algorithms in their own threads.** Each gets its readings one by one. If a
  required one fails, the motors stop.
- **Saved worlds.** Check that the drone, topics, and mode fit, and never change
  the drone silently.
- First version: only start and stop. No reset, and no connecting to a Gazebo
  that already runs.

Don't build one common interface for Gazebo and MuJoCo: they work too
differently.

## Decided against

| Idea | Why |
| --- | --- |
| Radio delay and loss, GPS jamming and spoofing, swarms | Outside the project (2026-10-20) |
| Computing GPS reflections from the buildings in the world | Too much work for the gain |
| Writing the result files in larger blocks | Would save only about 1 % (measured 2026-10-22) |
