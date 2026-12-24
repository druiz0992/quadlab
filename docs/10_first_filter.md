# 10. Your first filter

In this tutorial you write a filter that estimates where a drone is, using
its GPS and IMU. You write the maths. RobotLab flies the drone, feeds your
filter, and gives you a score.

You need Python and basic vectors. Allow about an hour.

## What a filter does

The drone has two imperfect sensors:

| Sensor | Good | Bad |
| --- | --- | --- |
| **GPS** | Never drifts away | Noisy (about half a metre), and only 10 times per second |
| **IMU** (accelerometer and gyro) | Fast: 200 times per second, and smooth | Small errors add up, so it drifts within seconds |

A filter combines them, and does the same two things over and over:

1. **Predict:** "0.005 s passed and the IMU felt this, so I am now *here*."
2. **Correct:** "The GPS says I am *there*, so I move a bit towards it."

The whole art is in "a bit". Move too much, and you copy the GPS noise. Move
too little, and you drift.

## Step 1: Record one flight

You don't need to fly again for every change. Record one flight, then run
your filter on the recording as often as you like. It takes 2 seconds.

In a new terminal, from the project folder:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate

robotlab --headless --control-mode rotor-thrust \
  --drone configs/missions/square.json --drone configs/sensors/noisy.json \
  --drone configs/algorithms/record_replay.json --drone configs/control/lockstep.json \
  --duration 30 --output outputs/first-flight
```

The drone flies a square for 30 s with noisy sensors.

## Step 2: Copy the starter filter

```bash
cp src/robotlab/estimation/examples/starter_filter.py src/robotlab/estimation/my_filter.py
```

Open `src/robotlab/estimation/my_filter.py`. It has three methods for you:

| Method | When it is called | What it should do |
| --- | --- | --- |
| `predict_imu(imu, dt_s)` | Every IMU reading | Move the estimate `dt_s` seconds ahead |
| `update_gps(fix)` | Every GPS fix | Correct the estimate |
| `state()` | After every step | Return the estimate |

The starter does nothing in `predict_imu`, and jumps to every GPS fix.

## Step 3: Get your first score

```bash
robotlab-replay outputs/first-flight --output outputs/try-1 --estimator filter \
  --set 'algorithms.estimator_options={"filter": "robotlab.estimation.my_filter:MyFilter"}'
```

Use a new `--output` name for every try (`try-2`, `try-3`, ...).

At the end you see `position_m`. Look at `rmse`: the typical error in metres.
The starter scores **about 1.0 m**. Velocity and attitude errors are in
`outputs/try-1/metrics.json`, under `estimation`, then `errors`.

## Step 4: Improve it

Do these one at a time, and look at your score after each. The numbers are
what a simple solution reaches. Yours will differ a little, because the sensor
noise is random on every flight.

| | Your task | Look at | Expect about |
| --- | --- | --- | --- |
| | Starter | `position_m` | 1.0 m |
| **A** | Keep moving between fixes, and correct gently | `position_m` | 0.55 m |
| **B** | Follow the drone's rotation with the gyro | `attitude_deg` | from 124° to 1.6° |
| **C** | Use the accelerometer to predict the velocity | `position_m`, `velocity_mps` | 0.45 m, 0.37 m/s |
| **D** | Let the maths choose the gains: a Kalman filter | `position_m` | 0.45 m, without trying gains |
| | The built-in EKF, to compare with | `position_m` | 0.3 to 0.4 m |

### A. Keep moving, and correct gently

- In `predict_imu`, use `self.velocity` to move `self.position`.
- In `update_gps`, don't jump. Work out how far off you are
  (`fix.position_enu_m - self.position`) and move only part of the way. That
  part is your **gain**, a number from 0 to 1.
- If you are always behind the GPS in one direction, your velocity is wrong.
  So correct `self.velocity` with the same difference and a second gain.

Try some gains. What happens with 0.05? And with 1.0?

### B. Follow the rotation

`imu.angular_rate_rad_s` says how fast the drone turns, in rad/s around its
own axes. Multiply it by `dt_s` for a small rotation, and add it to the
attitude.

`scipy` does the hard part. `Rotation.from_rotvec(...)` makes a rotation from
a small turn, and `a * b` combines two. The order matters: the gyro measures
in the drone's own axes, so the new turn goes on the **right**.

### C. Use the accelerometer

The accelerometer does not measure acceleration alone: it also feels the
ground or the rotors holding the drone up. **Example:** a drone hovering
perfectly still reads +9.81 m/s² upwards, not 0.

To get the real acceleration:

1. rotate `imu.specific_force_mps2` from the drone's axes to world axes, with
   your attitude from step B;
2. add gravity, which is (0, 0, −9.81):
   `from robotlab.core.frames import GRAVITY`.

Then use it to change `self.velocity`. You now predict better, so try smaller
gains.

### D. A Kalman filter

So far you chose the gains by hand. A Kalman filter keeps track of **how sure
it is**, and computes the best gain from that. When it is unsure, it listens
to the GPS. When it is sure, it mostly ignores it.

Now you also track a covariance matrix `P`: grow it in `predict_imu`, shrink
it in `update_gps`. You don't have to write the matrix algebra yourself: see
[Shared building blocks](5_estimation.md#shared-building-blocks). For a worked
example, read `estimation/examples/imu_gps_filter.py`, after trying it
yourself.

**A trap to know about.** Tell the filter honestly how bad the IMU is. If you
claim it is nearly perfect, the filter becomes too sure of itself, decides
that the GPS must be wrong, and ignores it. This is called *gate lock-out*.
You can see it with the example filter on your recording:

```bash
robotlab-replay outputs/first-flight --output outputs/overconfident --estimator filter \
  --set 'algorithms.estimator_options={"filter": "robotlab.estimation.examples.imu_gps_filter:ImuGpsFilter"}'
```

It scores **about 17 m**, because it rejected half of the GPS fixes. Now add one
option that says "the accelerometer is not that good":

```bash
robotlab-replay outputs/first-flight --output outputs/honest --estimator filter \
  --set 'algorithms.estimator_options={"filter": "robotlab.estimation.examples.imu_gps_filter:ImuGpsFilter", "filter_options": {"accel_std_mps2": 2.0}}'
```

Now it scores **about 0.45 m**.

## Step 5: Watch it fly

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/missions/square.json --drone configs/sensors/noisy.json \
  --drone configs/algorithms/my_filter.json --drone configs/control/lockstep.json \
  --duration 30 --output outputs/my-filter-live
```

In Rerun, the **blue** drone is the real one and the **pink** one is your
estimate. The tab **EKF vs truth** shows your error over time.

The drone still flies with its true position, so a bad filter can't crash it.

`configs/algorithms/my_filter.json` is the settings file that selects your
filter. Open it to see how little it needs.

## Step 6: Compare with the built-in EKF

```bash
robotlab-replay outputs/first-flight --output outputs/builtin-ekf --estimator gps_imu_ekf
```

## If something goes wrong

| You see | Cause |
| --- | --- |
| `Cannot import filter module 'robotlab.estimation.my_filter'` | Step 2 was skipped, or there is a mistake in your file. The rest of the message says which |
| `... is not empty; use a fresh replay output` | The output folder exists already: use a new name |
| The error grows and grows | Often a sign mistake, or a rotation applied the wrong way round. Go back to the last step that worked |
| `nan` in the results | A division by zero, or a gain far too large |

## Where to go next

- **Harder sensors:** record a flight with `configs/sensors/sensor_errors.json`
  instead of `noisy.json`. That GPS error drifts slowly, and even the EKF
  can't remove it: it scores 1.8 m, about the same as the starter. Why?
- **More sensors:** add `update_baro` or `update_magnetometer`
  ([5 Estimation](5_estimation.md#writing-your-own-filter)).
- **Trust it with the drone:** let it steer on your estimate
  ([5 Estimation](5_estimation.md#flying-on-the-estimate)).
