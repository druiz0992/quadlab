# 5. State estimation

An **estimator** works out where the robot is, how fast it moves, and how it
is tilted, from imperfect sensors. This guide covers:

- the built-in estimator, an EKF for GPS and IMU;
- how to write your own filter;
- how to test and compare filters.

New to this? Start with [10 Your first filter](10_first_filter.md).

Estimators never see the simulator's true position, true sensor errors, wind,
or faults. RobotLab uses the truth only to make the sensor readings and to
score the result.

## Trying the built-in EKF

```bash
robotlab --headless --rerun --control-mode rotor-thrust \
  --drone configs/missions/square.json --drone configs/sensors/sensor_errors.json \
  --drone configs/algorithms/ekf_observer.json --drone configs/control/lockstep.json \
  --duration 45 --output outputs/ekf
```

In Rerun, the blue drone is the true one and the pink one is the estimate. The
tab **EKF vs truth** compares them.

### Flying on the estimate

There are two ways to run an estimator:

| Settings file | The drone steers on | Use it to |
| --- | --- | --- |
| `configs/algorithms/ekf_observer.json` | the truth | test an estimator: it can be wrong without crashing the drone |
| `configs/algorithms/ekf_in_the_loop.json` | **the estimate** | see whether the estimate is good enough to fly with |

To fly on your own filter, take the second file and replace the estimator by
yours. The setting that matters is
`"control_state_source": "estimate"` in the `algorithms` section.

**You can fly on only a part of your estimate.** The rest stays true. That is the
safest way to try a new filter, one step at a time:

```json
{"algorithms": {"control_state_source": "estimate",
                "control_estimate_parts": ["attitude", "body_rates"]}}
```

The parts are `position`, `velocity`, `attitude`, and `body_rates` (the turn rate, from
the gyro). The default is all four.

## Writing your own filter

You write one class with the maths. RobotLab handles the timing, the sensor
positions, and the units. The class has:

- exactly **one `predict_<sensor>`** method. That sensor drives the filter:
  each reading moves the estimate ahead in time;
- **one `update_<sensor>`** method for every sensor that corrects it;
- **`state()`**, which returns the estimate.

**Example:** `predict_imu`, `update_gps`, and `state` make a GPS and IMU
filter. Add `update_baro`, and it also uses the barometer whenever one is
switched on.

| Method | You get |
| --- | --- |
| `predict_imu(ImuInput, dt_s)` | Specific force (m/s²) and turn rate (rad/s) in the robot's axes. Assume they stay the same for `dt_s` seconds |
| `predict_wheel_encoders(WheelMotion, dt_s)` | For each wheel: its position and rolling direction (robot's x and y), and its speed (m/s) |
| `update_gps(GpsFix)` | Antenna position in metres east, north, up; its 3×3 covariance; where the antenna sits on the robot; velocity if the receiver reports it |
| `update_magnetometer(MagneticField)` | Magnetic field in the robot's axes (µT), and its covariance |
| `update_baro(BaroAltitude)` | Height above the GPS reference (m), and its variance |
| `update_wheel_encoders(WheelMotion)` | As above, to correct a filter that the IMU drives |
| `predict_<sensor>` or `update_<sensor>` for any other sensor | Its reading, unchanged |
| `state()` | Return an `EstimatedState`. Attitude is a quaternion x, y, z, w; the covariance uses a right attitude error |

**What an update returns.** Return an `Innovation`: how surprising the
measurement was, and whether you accepted it. Return None if you used the
measurement only to start the filter.

**Which sensor should drive?** The one that is fast and never stops, usually
the IMU. If you have an IMU and wheel encoders, let the IMU predict and the
wheels correct.

**Timing.** Sensors may have any rate. RobotLab predicts up to the exact time
of each measurement before it calls your update. Two readings of the driving
sensor may be at most 0.1 s apart (`max_driver_interval_s`); otherwise the
run stops with an error.

**A filter with only the IMU.** Attitude filters such as Mahony or Madgwick need no
second sensor: the gyro predicts, and the accelerometer shows which way is up. Do both in
`predict_imu`, and add `corrects_itself = True` to your class. Without that line RobotLab
stops you, because a filter that nothing corrects is usually a mistake. Return only the
attitude: `EstimatedState(quaternion_xyzw=q)`.

An optional `summary()` method returns a dictionary for `summary.json`. The
exact rules are at the top of `estimation/filter/protocol.py`.

### Selecting your filter

```json
{"algorithms": {"estimator": "filter",
                "estimator_options": {"filter": "mypkg.my_ekf:MyEkf",
                                      "filter_options": {"gyro_std_rad_s": 0.003},
                                      "gps_std_m": [0.5, 0.5, 0.8],
                                      "magnetometer_std_ut": 1.0, "baro_std_m": 0.5}}}
```

- `filter`: your module and class. It is created as `MyEkf(filter_options)`.
  A factory works too: `"mypkg.my_ekf:MyEkf.from_options"`.
- `gps_std_m`, `magnetometer_std_ut`, and `baro_std_m`: how much noise to
  expect from those sensors.

### Examples to read

| File in `estimation/examples/` | What it shows | Tested result |
| --- | --- | --- |
| `starter_filter.py` | The smallest filter that runs | See the [tutorial](10_first_filter.md) |
| `imu_gps_filter.py` | Kalman filter for position and velocity; attitude from the gyro only | 2.0 m and 0.85° on a 10 s square with sensor errors (EKF: 1.6 m and 1.3°) |
| `wheel_odometry_filter.py` | Driven by wheel encoders, corrected by GPS | 2 cm and 0.09° in the `car_circle` test |
| `complementary_estimator.py` | A complete estimator without the filter helper | – |

Their limits:

- `imu_gps_filter.py` does not estimate sensor bias, so it drifts on longer
  runs. Its default `accel_std_mps2` (0.2) is too optimistic for
  `configs/sensors/noisy.json`: it then ignores the GPS and ends 17 m off. Use
  2.0 there ([why](10_first_filter.md#d-a-kalman-filter)).
- `wheel_odometry_filter.py` can see sideways speed only through the steering
  angle, so its velocity is noisy (0.6 m/s).

### Shared building blocks

You don't have to write your own matrix algebra. `estimation/filter/` has the
parts that the EKF and the examples use:

| Part | What it does |
| --- | --- |
| `StateLayout` (`state_layout.py`) | Names the blocks of your state, so you don't count rows. `StateLayout.of("position", "velocity")` has 6 rows, and `index("velocity")` gives rows 3 to 5 |
| `gps_position`, `gps_velocity`, `baro_altitude`, `magnetometer_field` (`models.py`) | Compare a measurement with your state, and give the difference, the Jacobian, and the noise |
| `kalman_update` (`kalman.py`) | One Kalman update. It rejects measurements that are too surprising |

With these, adding a sensor is one short method:

```python
def update_baro(self, baro: BaroAltitude) -> Innovation:
    z = baro_altitude(LAYOUT, baro, position_m=self.position)
    correction = kalman_update(self.P, z, self.baro_gate_squared)
    if correction.delta is not None:  # None: rejected
        self._inject(correction.delta, correction.covariance)
    return correction.innovation
```

`correction.delta` is the change to add to your state. For attitude, turn it
into a small rotation instead of adding it. Standard block names fix the
meaning: `attitude` is a small rotation in the robot's axes, `yaw` is a turn
around the vertical, and biases are in the robot's axes.
`estimated_state(P, ...)` then builds the result for `state()`.

## Late readings

Real sensors are late. **Example:** a GPS fix measured at 1.00 s arrives at
1.12 s. Meanwhile your filter has used the IMU up to 1.12 s. Using the old
fix as if it were new would pull the estimate back to where the drone *was*.

RobotLab solves this for every filter, so yours needs no extra code:

1. It keeps copies of your filter from the last half second.
2. When a late reading arrives, it takes the copy from just before 1.00 s.
3. It gives that copy the fix, and then all the later readings again.

The result is the same as if the fix had been on time. Between 1.00 s and
1.12 s the estimate simply did not know about the fix yet.

| Option in `estimator_options` | Default | Meaning |
| --- | --- | --- |
| `max_late_s` | 0.5 | How late a reading may be. 0 turns this off |

- Later measurements are dropped and counted in `rejected_timing`. An IMU reading
  that late stops the run, because the filter can't work without it.
- Your filter must be copyable (`copy.deepcopy`). Normal Python and NumPy values
  are. An open file is not; then you get a clear error.
- Your `predict` and `update` methods run more than once for the same reading. Keep
  everything that they change inside the filter object, not in global variables.
- An estimator that handles its own samples, like the `ComplementaryEstimator`
  example, does not get this help.

**Measured:** a 20 s circle on the EKF with `configs/sensors/noisy.json` and
`configs/scenarios/realistic_delays.json`, in lockstep:

| | Fixes used | Position error of the estimate |
| --- | --- | --- |
| No delays | 200 | 0.36 m |
| Realistic delays | 198 | 0.38 m |
| Realistic delays, `max_late_s: 0` | 0 | 4.5 m, and the drone touched the ground |

## Smoothing sensor readings

The word "filter" has two meanings:

| | Does | Example |
| --- | --- | --- |
| **State estimator** (above) | Combines sensors into a position or attitude | Kalman, Mahony |
| **Smoothing filter** (here) | Cleans up one sensor, before anyone uses it | Low-pass, notch, outlier removal |

A smoothing filter is a class with one method: a reading goes in, and the changed reading
comes out. Return None to throw a reading away.

```python
class MyLowPass:
    def __init__(self, context, options): ...
    def apply(self, reading, sim_time_ns):
        ...
        return with_imu_values(reading, smooth_force, smooth_rate)
```

Choose in the settings which sensor it cleans, and **for whom**:

```json
{"algorithms": {"sensor_filters": {
  "estimator": [{"sensor": "imu", "filter": "mypkg.smooth:MyLowPass",
                 "options": {"cutoff_hz": 60}}],
  "control": [{"sensor": "imu", "filter": "mypkg.smooth:MyNotch"}]}}}
```

- `estimator`: what your state estimator gets.
- `control`: the gyro (and airspeed) that the controller uses when it flies on an
  estimate. With `control_state_source: "truth"` there is nothing to smooth.
- Several filters for one sensor run in the order of the list.

**Smoothing has a price: delay.** A 30 Hz low-pass is about 5 ms late. That is usually fine
for looking at data. For a fast controller it can make the drone unstable. A Kalman filter
expects unsmoothed noise, so smoothing its input often makes it worse, not better.

**Try it both ways in one flight.** Observers have their own `sensor_filters`:

```json
{"algorithms": {"estimator": "gps_imu_ekf",
                "observers": [{"name": "smoothed", "estimator": "gps_imu_ekf",
                               "sensor_filters": [{"sensor": "imu",
                                 "filter": "robotlab.estimation.examples.imu_low_pass:ImuLowPass"}]}]}}
```

Recordings always keep the original readings, so smoothing works with `robotlab-replay` too.
The rules are at the top of `estimation/smoothing.py`; `estimation/examples/imu_low_pass.py`
is an example.

## Testing and comparing filters

From quick to realistic:

1. **`check_estimator`** (`robotlab.testing.plugins`) in a unit test: does the
   filter follow the rules? Use it with `FilterEstimator` and your options.
2. **`robotlab-replay`** on a recorded flight: a score in 2 seconds. The
   [tutorial](10_first_filter.md) uses this.
3. **`robotlab-eval-estimators`** on made-up motions, without Gazebo
   ([scenarios](7_experiments.md#estimator-scenario-suite)).
4. **As observers in one live flight**, next to the EKF
   ([observers](7_experiments.md#observer-estimators)).
5. **Steering the drone** on the estimate ([above](#flying-on-the-estimate)).

[7 Experiments](7_experiments.md#metrics-metricsjson) explains the scores.

## How the built-in EKF works

`estimation/gps_imu_ekf/ekf.py` is an error-state Kalman filter with 15 values:

| Block | Meaning |
| --- | --- |
| Position, velocity | Of the robot's centre, in metres east, north, up |
| Attitude | Quaternion x, y, z, w: rotates the robot's axes to world axes |
| Accelerometer bias | A constant error of the accelerometer (m/s²), robot's axes |
| Gyro bias | A constant error of the gyro (rad/s), robot's axes |

- **Predict:** add gravity to the measured force, and integrate it and the turn
  rate until the next reading.
- **Correct:** compare the GPS with the antenna's expected position. A fix that
  is too far off is rejected (*gating*, limit `gps_gate_squared`).
- **Start:** the first GPS fix sets the position
  (`initialize_position_from_gps`). It counts as a start, not as a correction.
- **GPS accuracy:** the EKF uses the accuracy that the receiver reports
  (`use_receiver_gps_accuracy`). Without it, it uses `gps_std_m`.

The method follows
[Solà, Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508),
in a simple form for learning.

### Settings

The `ekf` section holds what the filter **believes**. It is separate from the
real sensor errors, so you can see what happens if the filter believes the
wrong thing.

```json
{
  "ekf": {
    "initial_position_m": [0, 0, 0],
    "initial_velocity_mps": [0, 0, 0],
    "initial_rotation_deg": [0, 0, 0],
    "initial_position_std_m": 5.0,
    "gps_std_m": [0.5, 0.5, 0.8],
    "accel_std_mps2": 0.08,
    "gyro_std_rad_s": 0.003
  }
}
```

| Setting | Meaning |
| --- | --- |
| `initial_...` | Where the filter thinks it starts. The default position is zero, not the true one |
| `initial_..._std_...` | How unsure it is about that, per axis |
| `gps_std_m` | Expected GPS noise east, north, up |
| `accel_std_mps2`, `gyro_std_rad_s` | Expected noise of **one IMU reading** |
| `accel_bias_walk`, `gyro_bias_walk` | How fast the biases may change, in (m/s²)/√s and (rad/s)/√s |

`configs/vehicles/quad_x.json` lists every setting with its default.

### What it needs

- An IMU at the robot's centre (it may be rotated), and a GPS (it may be
  anywhere on the robot).
- A world made by RobotLab. The filter takes the map's origin from the world
  file, never from the truth. GPS height is height above sea level: 650 m
  there is 0 m in the world.

### What it can't do

- **Tell heading while hovering.** One GPS antenna says where you are, not
  which way you face. Heading becomes visible only when the drone accelerates.
- **Remove slowly drifting GPS error.** The filter expects a new, independent
  error at each fix. Real GPS errors stay similar for a minute or so, and no
  filter can see that with these sensors alone.
- **Recover from being wrong.** It has no fault detection and does not restart.

### Measured behaviour

Single runs, to show typical effects.

**With realistic sensor errors** (`sensor_errors.json`, 30 s hover): the
estimate followed the drifting GPS error, about 1 m north and 1.2 m down. It
found the roll and pitch gyro biases to within 0.0002 rad/s. It could not find
the yaw gyro bias or the horizontal accelerometer biases, because a level
hover does not show them. Its attitude error was 2.36° in the
`step_wind_seeds` batch, and it was too sure of itself (mean NEES 150, where
15 would be right).

**With faults** (a flight through gate G1 of the circuit; without faults the
error stayed below 1 cm):

| Settings file | What happened |
| --- | --- |
| `configs/faults/imu_faults.json` | Spikes and a stuck axis cost at most 10 cm. A sudden yaw gyro error stayed **unnoticed**: the heading was 17° off after 24 s of hovering |
| `configs/faults/gps_faults.json` | The filter **got lost**, by hundreds of metres (below) |

How it got lost is worth knowing. The GPS jumped by 4.6 m, and the filter first
rejected the jump. While it rejected fixes it became less sure of its position,
until it accepted the wrong ones and tilted its attitude by 9° to explain them.
When the GPS was right again, the filter rejected the *correct* fixes for the
rest of the flight. This is called **gate lock-out**, a known weakness of this
kind of filter.

## How it fits together

```text
sensor bus (imu, gps, ...)
   → FilterNode: checks times, converts units and positions
      → your filter: predict_... / update_...
         → estimate → Rerun, estimates.jsonl, scores
```

| Code | Job |
| --- | --- |
| `estimation/filter/node.py` | Calls your filter in the right order and at the right times |
| `estimation/filter/measurements.py` | Converts readings: sensor mounts, GPS to metres, wheel geometry |
| `estimation/filter/history.py` | Remembers the last half second, for late readings |
| `estimation/filter/estimator.py` | The `filter` option: connects a filter to a run |
| `estimation/gps_imu_ekf/ekf.py` | The built-in EKF, and nothing else |
| `estimation/smoothing.py` | Runs the smoothing filters |
| `estimation/lie.py` | Rotation maths: `skew`, `right_jacobian`, and its inverse |
| `core/measurements.py` | `Sample`, `ImuReading`, `GpsReading`, `EstimatedState` |
| `core/geodesy.py` | GPS latitude and longitude to metres, and back |

None of this code depends on Gazebo or Rerun.

The node also checks every sample: correct type and frame, no gaps, and time
always moving forward. A violation stops the run with an error. A lost GPS fix
is not a violation: the filter simply keeps predicting.

In code outside a run, read estimates with
`node.estimates.subscribe(capacity=128)`.

## Results

`estimates.jsonl` has one line per estimate: time, position, velocity,
attitude, biases, and covariance. Parts that your filter does not estimate are
`null`. The file grows quickly.

`summary.json` has, under `algorithms.estimator_summary`:

| Entry | Meaning |
| --- | --- |
| `updates`, `outliers` | Corrections accepted and rejected, per sensor. **Many outliers are a warning sign** |
| `rejected_timing` | Measurements dropped: more than `max_late_s` late, or older than the first IMU reading |
| `initialized_s` | When the first measurement of a sensor set the state |
| `filter_summary` | What your own `summary()` returned |

## Tests

Unit tests are in `tests/unit/estimation/`. They cover the maths (also against
numerical derivatives), timing, conversions, and the examples.
`tests/integration/test_gazebo_ekf.py` flies the EKF in Gazebo.

## Older recordings and results

- *2026-10-22:* the first GPS fix now sets the position, and the receiver's
  own accuracy is used. Set `initialize_position_from_gps` and
  `use_receiver_gps_accuracy` to false for the old behaviour. On
  `step_wind_seeds`, the attitude error fell from 2.23° to 2.05° and NEES from
  137 to 110.
- *2026-10-25:* the `--ekf` option was removed; use `ekf_observer.json`. The
  settings `reorder_capacity`, `max_sensor_lag_sim_s`, and
  `sensor_watchdog_wall_s` went with it. Old recordings still replay.
