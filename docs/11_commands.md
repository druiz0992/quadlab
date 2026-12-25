# 11. Command list

Ready-made commands to copy. Run them from the project folder, after this
once in every new terminal:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
```

Use a new `--output` folder for every run: an existing one is overwritten.
What each option means is in the [README](../README.md#options).

## Fly a drone

Fly the drone with the keyboard through the obstacle circuit.

```bash
robotlab --keyboard --headless --scene worlds/circuit.json --output outputs/keyboard
```

The same, with the EKF's estimate shown next to the truth.

```bash
robotlab --keyboard --headless --drone configs/algorithms/ekf_observer.json --scene worlds/circuit.json --output outputs/live-ekf
```

Fly to a waypoint by itself, with Gazebo, Rerun, camera, and lidar.

```bash
robotlab --render-sensors --duration 20 --output outputs/waypoint
```

Record without any window.

```bash
robotlab --headless --duration 10 --output outputs/headless
robotlab --headless --control-mode rotor-thrust --duration 10 --output outputs/thrust-hover
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --control-mode rotor-thrust --duration 15 --output outputs/ekf-hover
```

Start on the ground and take off by itself.

```bash
robotlab --keyboard --headless --drone configs/scenarios/ground_start.json --output outputs/ground-start
```

Missions that are scored against the truth (`metrics.json`).

```bash
robotlab --headless --control-mode rotor-thrust --drone configs/missions/square.json \
  --drone configs/algorithms/ekf_observer.json --drone configs/control/lockstep.json \
  --duration 45 --output outputs/square
robotlab --headless --control-mode rotor-thrust --scene worlds/circuit.json \
  --drone configs/missions/circuit_lap.json --drone configs/control/lockstep.json \
  --duration 120 --output outputs/circuit-lap
```

Quadplane: take off, fly a square like a plane at 40 m, return, and land.

```bash
robotlab --headless --rerun --control-mode rotor-thrust --scene worlds/airfield.json \
  --drone configs/vehicles/kite_quadplane.json --drone configs/algorithms/quadplane_autopilot.json \
  --drone configs/control/lockstep.json --duration 160 --output outputs/quadplane
```

Race against three opponents through eight gates. Fly forward to start. The
second command flies by itself, so you can watch.

```bash
robotlab --keyboard --headless --scene worlds/drone_race.json \
  --drone configs/scenarios/drone_race.json --output outputs/drone-race
robotlab --headless --rerun --control-mode rotor-thrust --scene worlds/drone_race.json \
  --drone configs/scenarios/drone_race.json --drone configs/missions/drone_race_laps.json \
  --drone configs/control/lockstep.json --duration 135 --output outputs/drone-race-auto
```

## Choose a drone and its settings

Other drones: micro, 5-inch racer with FPV camera, and heavy lift.

```bash
robotlab --keyboard --headless --drone configs/vehicles/micro.json --output outputs/micro
robotlab --keyboard --headless --scene worlds/circuit.json \
  --drone configs/scenarios/racing_fpv.json --output outputs/racing
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/vehicles/heavy_lift.json --duration 20 --output outputs/heavy
robotlab --keyboard --headless --scene worlds/circuit.json \
  --drone configs/scenarios/freestyle_fpv.json --output outputs/freestyle
```

Combine settings files. Each file is a building block; repeat `--drone` to stack them, and later files win.

```bash
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --control-mode rotor-thrust \
  --drone configs/vehicles/10in_4s.json --drone configs/sensors/sensor_errors.json \
  --drone configs/environment/turbulence.json --duration 30 --output outputs/combined
robotlab --keyboard --headless --drone configs/vehicles/quad_x.json --output outputs/configured
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --control-mode rotor-thrust \
  --drone configs/scenarios/disturbances.json --duration 25 --output outputs/disturbances
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --control-mode rotor-thrust \
  --drone configs/sensors/imu_vibration.json --duration 20 --output outputs/imu-vibration
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --control-mode rotor-thrust \
  --drone configs/sensors/sensor_errors.json --duration 30 --output outputs/sensor-errors
```

Empty battery, turbulence, ground effect, and a 10-inch drone.

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/vehicles/battery_low.json --duration 60 --output outputs/battery
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/environment/turbulence.json --duration 20 --output outputs/turbulence
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/scenarios/ground_effect_hover.json --duration 10 --output outputs/ground-effect
robotlab --keyboard --headless --scene worlds/circuit.json \
  --drone configs/vehicles/10in_4s.json --output outputs/preset
```

Realistic controller timing: 250 Hz attitude loop, 50 Hz position loop, and delays.

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/control/control_timing.json --duration 20 --output outputs/control-timing
```

Fly on the EKF with noisy sensors and realistic delays everywhere:

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/missions/circle.json --drone configs/algorithms/ekf_in_the_loop.json \
  --drone configs/sensors/noisy.json --drone configs/scenarios/realistic_delays.json \
  --duration 20 --output outputs/realistic-delays
```

## Sensors

3D lidar like the Livox Mid-360, with noise and lost points.

```bash
robotlab --headless --rerun --scene worlds/circuit.json --drone configs/sensors/lidar_livox_mid360.json \
  --drone configs/control/lockstep.json --duration 20 --output outputs/livox
```

The same lidar in fog (also `rain.json` and `dust.json`).

```bash
robotlab --headless --rerun --scene worlds/circuit.json --drone configs/sensors/lidar_livox_mid360.json \
  --drone configs/environment/fog.json --drone configs/control/lockstep.json --duration 20 --output outputs/fog
```

Compass, downward distance sensor with optical flow, and 3D lidar.

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/sensors/magnetometer.json --drone configs/sensors/downward.json \
  --drone configs/sensors/lidar_3d.json --duration 20 --output outputs/new-sensors
```

Battery monitor on the racer. See the Battery and Sensor status tabs in Rerun.

```bash
robotlab --headless --rerun --control-mode rotor-thrust --drone configs/vehicles/racing_5in.json \
  --drone configs/sensors/battery_monitor.json --duration 20 --output outputs/battery-monitor
```

Barometer with offset, drift, and noise.

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/sensors/baro.json --duration 20 --output outputs/baro
```

Calibrate the compass, then fly with the result.

```bash
robotlab-magcal --drone configs/sensors/magnetometer.json --output outputs/magcal
robotlab --headless --control-mode rotor-thrust --drone configs/sensors/magnetometer.json \
  --drone outputs/magcal/magnetometer-calibration.json --duration 20 --output outputs/calibrated
```

Calibrate the IMU, then fly with the result.

```bash
robotlab-imucal --drone configs/sensors/imu_consumer_mems.json --startup-gyro-s 2 --output outputs/imucal
robotlab --headless --control-mode rotor-thrust --drone configs/sensors/imu_consumer_mems.json \
  --drone configs/scenarios/ground_start.json --drone outputs/imucal/imu-calibration.json \
  --duration 20 --output outputs/imu-calibrated
```

## Weather, faults, and payload

Air drag, extra lift in forward flight, and vortex ring state.

```bash
robotlab --headless --rerun --control-mode rotor-thrust --drone configs/vehicles/racing_5in.json \
  --drone configs/environment/aerodynamics.json --drone configs/control/lockstep.json \
  --duration 20 --output outputs/aero
```

Cold weather, 0 °C: the battery empties sooner, and the IMU drifts while it warms up.

```bash
robotlab --headless --rerun --control-mode rotor-thrust --drone configs/vehicles/battery_low.json \
  --drone configs/environment/cold_weather.json --drone configs/control/lockstep.json \
  --duration 60 --output outputs/cold
```

A damaged propeller or a stopped motor.

```bash
robotlab --headless --rerun --control-mode rotor-thrust --drone configs/faults/motor_degraded.json \
  --drone configs/control/lockstep.json --duration 15 --output outputs/motor-degraded
```

Sensor faults: no GPS or wrong GPS near a gate, or a faulty IMU.

```bash
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --scene worlds/circuit.json --target 11 0 1.8 \
  --drone configs/faults/gps_faults.json --duration 28 --output outputs/gps-faults
robotlab --headless --rerun --drone configs/algorithms/ekf_observer.json --scene worlds/circuit.json --target 11 0 1.8 \
  --drone configs/faults/imu_faults.json --duration 28 --output outputs/imu-faults
```

Fly home and land when the battery is low (it starts at 15 %).

```bash
robotlab --headless --rerun --control-mode rotor-thrust --drone configs/vehicles/battery_low.json \
  --drone configs/control/failsafe_rth.json --drone configs/control/lockstep.json \
  --duration 40 --output outputs/failsafe
```

Payload on a cable. W/S lowers and raises the hook; 8 drops or picks up the box.

```bash
robotlab --keyboard --headless --drone configs/scenarios/tethered_delivery.json --output outputs/delivery
```

## Worlds and recordings

Hills, and obstacles that move.

```bash
robotlab --keyboard --headless --scene worlds/hills.json --drone configs/scenarios/ground_start.json --output outputs/hills
robotlab --headless --rerun --scene worlds/moving.json --control-mode rotor-thrust \
  --drone configs/control/lockstep.json --duration 20 --output outputs/moving
```

Worlds: only generate one, edit it, or fly a saved one.

```bash
robotlab --generate-only --output outputs/world-preview
robotlab --edit --scene worlds/circuit.json --output outputs/circuit-editor
robotlab --world worlds/my-world.sdf --render-sensors --duration 20 --output outputs/saved
```

Open a recording.

```bash
rerun outputs/headless/flight.rrd
```

## Test and compare algorithms

Fly on the EKF's estimate instead of the truth.

```bash
robotlab --headless --control-mode rotor-thrust --drone configs/missions/square.json \
  --drone configs/algorithms/ekf_in_the_loop.json --drone configs/control/lockstep.json \
  --duration 45 --output outputs/ekf-in-the-loop
```

Lockstep: Gazebo waits for Python, so every run gives the same flight. Not with `--keyboard`.

```bash
robotlab --headless --control-mode rotor-thrust --drone configs/vehicles/racing_5in.json \
  --drone configs/control/lockstep.json --duration 20 --output outputs/lockstep
```

Record one flight, then run estimators on the recording without Gazebo.

```bash
robotlab --headless --control-mode rotor-thrust --drone configs/control/lockstep.json \
  --drone configs/missions/square.json --drone configs/algorithms/ekf_observer.json \
  --drone configs/algorithms/record_replay.json --duration 30 --output outputs/rec
robotlab-replay outputs/rec --output outputs/rec-ekf
robotlab-replay outputs/rec --output outputs/rec-mine --estimator mypkg.filters:MyFilter
robotlab-replay outputs/rec --output outputs/rec-cmp --estimator gps_imu_ekf \
  --estimator mypkg.filters:MyFilter            # side by side: comparison.md
# Filters: write only the maths (one predict_<kind>, e.g. predict_imu or
# predict_wheel_encoders, update_gps/_magnetometer/_baro, state), e.g. from
# estimation/examples/imu_gps_filter.py or wheel_odometry_filter.py; select it with
# algorithms.estimator "filter" + estimator_options.filter (docs/5_estimation.md)
# Start new algorithms from estimation/examples/complementary_estimator.py or control/examples/cascaded_pd_rotor_controller.py and
# test them with robotlab.testing.plugins.check_estimator / check_controller;
# score estimators on shared scenarios (no Gazebo): robotlab-eval-estimators --output outputs/bench
# (your own: --candidates mypkg.bench:CANDIDATES, docs/7_experiments.md)
# several estimators in one live run: configs/algorithms/ekf_with_observers.json
```

Record a flight with camera images, and write it as a EuRoC sequence for visual odometry
tools such as FusionLab ([7 Experiments](7_experiments.md#export-for-visual-odometry-euroc)).

```bash
robotlab --headless --render-sensors --control-mode rotor-thrust \
  --scene worlds/textured_yard.json --drone configs/missions/square.json \
  --drone configs/algorithms/record_all.json --duration 20 --output outputs/vo-rec
robotlab-export-euroc outputs/vo-rec --output outputs/vo-euroc
```

Check a [dynamics model](12_dynamics.md) against a flight:

```bash
robotlab --headless --control-mode rotor-thrust \
  --drone configs/missions/figure_eight.json \
  --drone configs/algorithms/record_model_check.json \
  --drone configs/control/lockstep.json --duration 20 --output outputs/model-flight
robotlab-check-model outputs/model-flight
```

The same for a car. The recording also works with `robotlab-replay`:

```bash
robotlab --robot car --headless --scene worlds/airfield.json \
  --config configs/scenarios/route_airfield.json \
  --config configs/algorithms/record_replay.json --duration 40 --output outputs/car-drive
robotlab-check-model outputs/car-drive
```

Compare up to three finished flights in one picture:

```bash
robotlab-plot outputs/builtin outputs/my-controller --output outputs/compare.png
robotlab-plot outputs/builtin outputs/my-controller --from 5 --to 10   # zoom in
```

Fly many variations and compare them. `--save-baseline` stores the averages, and `--check` compares with them later.

```bash
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch --save-baseline
robotlab-batch configs/experiments/step_wind_seeds.json --output outputs/batch-2 --check
# Wheeled: track follower on four randomized cars around an airfield route
robotlab-batch configs/experiments/wheeled_route_randomized.json --output outputs/wheeled-batch
```

## Cars, tractors, and rovers

Rover, race car, and tractor. Arrows drive, Space brakes, and 1/2/3 pick the tractor's steering.

```bash
robotlab --robot car --keyboard --headless --scene worlds/airfield.json --output outputs/car
robotlab --robot rover --keyboard --headless --scene worlds/hills.json --output outputs/rover
robotlab --robot tractor --keyboard --headless --output outputs/tractor
# Race on the circuit against three track-following opponents (lap times in summary.json)
robotlab --robot car --keyboard --headless --scene worlds/race_circuit.json \
  --config configs/scenarios/race_opponents.json --output outputs/race
# Tractor ploughing the farm field (H lowers/raises the plough; RTK GPS), or towing a trailer
robotlab --keyboard --headless --scene worlds/farm_field.json --config configs/scenarios/field_plough.json --output outputs/plough
robotlab --keyboard --headless --scene worlds/farm_field.json --config configs/scenarios/tractor_trailer.json --output outputs/trailer
# Rover across drainage ditches (terrain "ditches")
robotlab --robot rover --keyboard --headless --scene worlds/ditch_field.json --output outputs/ditches
# Visual/lidar odometry testing: textured yard and a long plain corridor
robotlab --render-sensors --drone configs/sensors/lidar_3d.json --scene worlds/textured_yard.json --output outputs/yard
# Rover on rough off-road terrain
robotlab --robot rover --keyboard --headless --scene worlds/rover_terrain.json --output outputs/rover-terrain
# Your wheeled controller: algorithms.controller in a config layer; start from
# control/examples/speed_yaw_wheeled_controller.py and check it with check_wheeled_controller
```

## Two-legged robots

Two-legged robots in MuJoCo. The Microduck needs an external model ([9 Bipeds](9_bipeds.md)).

```bash
robotlab --robot biped --duration 10 --output outputs/biped
robotlab --config configs/bipeds/microduck.json --duration 10 --output outputs/duck
# Walk the Microduck with Pollen's velstand policy and the keyboard (download in docs/9_bipeds.md)
robotlab --config configs/bipeds/microduck_walk.json --keyboard --output outputs/duck-walk
# Your biped controller: start from control/examples/pose_hold_legged_controller.py, check it with
# check_legged_controller, select it with algorithms.controller
```
