# 9. Bipeds in MuJoCo

Two-legged robots run in **MuJoCo**, a simulator that is good at contacts. All other robots run in Gazebo.
Don't compare numbers between the two: their physics differ.

| Robot | What it can do |
| --- | --- |
| Test biped (built in) | Stand still. It has wide feet |
| Microduck, a small robot by Pollen Robotics | Walk with a ready-made policy and the keyboard |

You can write a controller for the joints. The sensors are an IMU and joint encoders.

## Running

```bash
pip install -e '.[dev,mujoco]'
robotlab --robot biped --duration 10 --output outputs/biped        # built-in test biped
robotlab --robot biped --generate-only --output outputs/biped-scene # writes scene.xml
# Pollen Robotics' Microduck: clone microduck_rl beside this repository
git clone https://github.com/pollen-robotics/microduck_rl ../microduck_rl
robotlab --config configs/bipeds/microduck.json --duration 10 --output outputs/duck
# Walk it with Pollen's velstand policy (Apache-2.0) and the keyboard
pip install -e '.[policies,gazebo]'   # onnxruntime; Rerun
curl -L --create-dirs -o ../microduck-policies/velstand.onnx \
  https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/velstand.onnx
robotlab --config configs/bipeds/microduck_walk.json --keyboard --output outputs/duck-walk
```

- The Microduck's 3D shapes have a licence that forbids copying them here. That is why you download the model
  next to this project; `biped.model_path` points to it.
- Without a policy the Microduck falls over in about a second. That is normal.
- **Keys:** ↑/↓ walk, ←/→ turn, A/D step sideways, Esc ends.
- `--keyboard` or `--rerun` shows the robot in Rerun and records `biped.rrd`.
- Options that only make sense for Gazebo are refused: `--world`, `--edit`, `--render-sensors`, `--scene`,
  `--target`, `--control-mode`.

## Model, settings, and timing

| Key | Meaning |
| --- | --- |
| `biped.model_path` | MJCF file, or `builtin:test_biped` |
| `biped.initial_keyframe`, `biped.imu_site` | start keyframe (qpos, ctrl) and the IMU site |
| `biped.add_floor` | add a z = 0 plane when the world has none |
| `biped.step_s`, `control_rate_hz`, `record_rate_hz` | physics step (s) and task rates (Hz) |
| `sensors.imu` | `enabled`, `rate_hz`, `error_model` (as the drone IMU) |
| `sensors.joint_encoders` | `enabled`, `rate_hz`, `counts_per_revolution`, `velocity_resolution_rad_s`, `position_noise_std_rad` (per sample), `seed` |
| `sensor_timing` | `imu`, `joint_encoders` latency/jitter/offset, `reorder_window_s`, `seed` |
| `biped.keyboard` | `max_forward_mps`, `max_left_mps`, `max_yaw_rate_rad_s`, `ramp_per_s` |
| `algorithms` | `controller`, `controller_options`, `control_state_source` (`truth`, `sensors` or `estimate`; [below](#standing-on-its-own-sensors)) |
| `biped.attitude_filter` | settings of the IMU tilt filter used with `estimate` ([below](#standing-on-its-own-sensors)) |
| `health` | `fall_tilt_deg`, `fall_height_fraction` |

**To use your own model** (MJCF), it needs a trunk that moves freely, a place for the IMU, a start pose
(keyframe), and position motors on its joints. RobotLab sets the time step and gravity itself, and reports the
model's own values in `summary.json.robot.model.overrides`.

Every rate must fit a whole number of physics steps (2 ms). By default: control 50 Hz, IMU 250 Hz, encoders
50 Hz. An IMU reading arrives one step after it was measured.

## Controllers

A controller is a class with one method: `update(state, request, dt_s)`. It returns the wanted angle of every
joint (`JointTargets`, rad), 50 times per second.

| You get | Contents |
| --- | --- |
| `context.legged` | Joint names and order, limits, motor gains, and the start pose |
| `state` | The newest joint and IMU readings, and the true pose of the trunk (`trunk`) |
| `request` | The walking command from the keyboard, or None |

With `control_state_source: "sensors"` or `"estimate"` you don't get the true pose. Angles beyond the limits are
cut off and counted in `limited_commands`.

### Standing on its own sensors

A real robot doesn't know its true pose; a balance policy needs at least which way is down. Three choices:

| `control_state_source` | The controller gets | Gravity for `onnx_policy` |
| --- | --- | --- |
| `truth` (default) | the true trunk pose (`state.trunk`) | exact |
| `sensors` | only the IMU and joint readings | the accelerometer alone: wrong whenever the trunk accelerates, so at every step |
| `estimate` | the IMU and joint readings, plus an *estimated* attitude (`state.attitude_xyzw`) | from the estimate |

`estimate` runs an IMU **tilt filter** (`estimation/attitude.py`) on every IMU reading. It turns the gyro, and pulls
the attitude slowly towards the accelerometer's "up". It uses the accelerometer *averaged* over a short time: single
readings jump with every footstep (3 to 40 m/s² on the Microduck), but the average points up. Heading (yaw) can't be
seen from gravity, so it drifts; that doesn't change which way is down. The filter starts at the first reading close to
1 g and converges fast for its first half second.

| `biped.attitude_filter` | Default | Meaning |
| --- | --- | --- |
| `tilt_gain_per_s` | 5.0 | How fast the attitude turns towards the measured up (1/s) |
| `bias_gain_per_s2` | 0.05 | How fast the gyro bias is learned |
| `accel_time_constant_s` | 0.3 | Averaging time of the accelerometer (s) |
| `accel_trust_band_mps2` | 5.0 | The averaged reading is trusted less as it moves this far from 1 g |
| `startup_s`, `startup_gain_factor` | 0.5, 4.0 | Faster start: for this long, this times the gain and no averaging |

`summary.json.control.attitude_filter` has the settings, counts, the learned gyro bias, and the filter's **tilt error
against truth** (median, 95th percentile, maximum, in degrees). That error is measured for you; the controller never
sees the truth.

**Result** (2026-12-25, 15-joint Microduck, velstand told 0.3 m/s forward, mouth closed, 60 s):

| Source | IMU | Falls? | Tilt error, median / 95% |
| --- | --- | --- | --- |
| `truth` | perfect | no | – |
| `sensors` | perfect | yes, at 6.8 s | – |
| `estimate` | perfect | no | 0.9° / 1.5° |
| `sensors` | noisy (5 seeds) | yes, all 5 | – |
| `estimate` | noisy (5 seeds) | no in 4 of 5 | 0.8–2.1° / 1.6–4.8° |

"Noisy" is a cheap MEMS IMU: gyro noise 0.0002 rad/s/√Hz and turn-on bias 0.01 rad/s; accelerometer noise
0.004 m/s²/√Hz and turn-on bias 0.1 m/s². The largest error, up to 19° (31° with noise), is at the start: the duck
lands from a few millimetres up, and the filter starts during the landing. The defaults were chosen on this run:
a slower gain or shorter averaging let it fall.

| `algorithms.controller` | Behaviour |
| --- | --- |
| empty or `hold` | hold the start keyframe's targets |
| `example` (`control/examples/pose_hold_legged_controller.py`) | hold plus forward-lean feedback on the joints in `lean_gains` (rad/rad; not a balance controller) |
| `onnx_policy` | an exported RL policy (see below) |
| `package.module:Class` | your controller; test it with `robotlab.testing.plugins.check_legged_controller` |

## Pollen's policies (`onnx_policy`)

A **policy** is a small neural network, trained to walk. `onnx_policy` (`control/onnx_policy.py`) runs one that Pollen
Robotics trained for the Microduck.

It gets 61 numbers (turn rate, direction of gravity, joint angles and speeds, its last action, and the walking command)
and gives the new joint angles.

**Joints are matched by name.** The policy file lists its joints (`joint_names`). Each one must be a joint of the
robot. Robot joints the policy does not list are *held* at their start-pose target, or at a value you give in
`held_targets_rad`.

**The mouth.** Since December 2026, the Microduck's mouth is a servo: the model has 15 joints, not 14. Two kinds of
policy exist, and both run:

| Policy | Inputs → outputs | On the 15-joint model |
| --- | --- | --- |
| Before 2026-12 (`velstand.onnx`, the sprint policy) | 61 → 14 | The mouth is held. Pollen's robot holds it closed (−0.087 rad): set `"held_targets_rad": {"mouth": -0.0872664626}` |
| Since 2026-12 (`layout` `mouth-v1`, e.g. object grasp) | 65 → 15 | The 65th input is the wanted mouth angle, `mouth_command_rad` |

A 65 → 15 policy says in its file who moves the mouth (`mouth`):

- `robot` (the default): the robot's software sets the mouth to `mouth_command_rad`, and the policy's mouth output is
  ignored, as on the real duck;
- `policy`: the policy's output moves the mouth.

| Option | Default | Meaning |
| --- | --- | --- |
| `policy_path` | – | The `.onnx` file |
| `action_scale` | from the file, else 1 | target = default pose + scale × output |
| `twist`, `twist_after_s` | `[0, 0, 0]`, 0 | A constant walking command (forward m/s, left m/s, turn rad/s) without a keyboard, from this time (s) |
| `held_targets_rad` | `{}` | Targets for joints the policy does not drive, by name (rad) |
| `mouth_command_rad` | −0.0873 (closed) | Wanted mouth angle, from −0.0873 (closed) to 0.5236 (open) |
| `mouth_owner` | from the file, else `robot` | Who moves the mouth: `robot` or `policy` |

`summary.json.control.controller_summary` lists the `held_joints`, the `mouth_owner`, and the `observation_width`.

**Results** (told to walk forward from 1 s; speed from 4 s to 12 s):

| Policy | Told 0.15 m/s | Told 0.3 m/s |
| --- | --- | --- |
| `velstand.onnx`, 14-joint model | does not walk | 0.13 m/s |
| `velstand.onnx`, 15-joint model, mouth closed | – | 0.15 m/s |
| Sprint (`pollen-robotics/microduck-sprint-2m-reference`), 14-joint model | – | 0.24 m/s |
| Sprint, 15-joint model, mouth closed | – | 0.25 m/s |

- **`velstand` walks slowly, and the motors are not the reason.** Pollen's own rehearsal script (microduck_rl
  `scripts/infer_policy.py`, CPU MuJoCo) walks it just as slowly: 0.135 m/s with simple motors, 0.11 m/s with the
  exact BAM motor model it was trained with (2026-12-25). The sprint policy is the faster walker.
- With `control_state_source: "sensors"` velstand falls (2.7 s on the 14-joint model, 2026-10-25; 6.8 s on the
  15-joint model); with `estimate` it walks ([standing on its own sensors](#standing-on-its-own-sensors)).
- The object-grasp policy (`pollen-robotics/microduck-object-grasp-v3`, 65 → 15, mouth moved by the policy) runs and
  moves its mouth. Given an object 0.1 m ahead, with no object there, it pecks at the floor and tips over after 9 s.
  This was not compared with Pollen's own simulation.

## Outputs

| File | Contents |
| --- | --- |
| `summary.json` | `completed`, `health` (`fallen`, `non_finite`, `simulator_warning`, `incomplete`, `interrupted`), `robot` (model provenance, joint names), `control` (controller, state source, ticks, limited commands, its `summary()`), `config`, `timing` (real-time factor), `sensors`, `bus` |
| `telemetry.jsonl` | trunk truth (position, quaternion xyzw, world velocity, body rates) and joint angles/velocities at `record_rate_hz`, plus the initial and final states |
| `commands.jsonl` | per control period: applied `joint_target_rad`, `requested_rad`, `limited` joint indices, `walk_command` when there is a request |
| `scene.xml` | `--generate-only`: the edited model, loadable on its own |
| `biped.rrd` | `--keyboard` or `--rerun`: Rerun recording |

## Tests

The unit tests use the built-in robot. The Microduck tests (`tests/integration/test_microduck.py`) need its model, and
for walking also the policy:

```bash
export ROBOTLAB_MICRODUCK_MODEL=../microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml
export ROBOTLAB_MICRODUCK_POLICY=../microduck-policies/velstand.onnx
```

## Training your own policy (optional)

RobotLab only runs policies; training happens in Pollen Robotics'
[microduck_rl](https://github.com/pollen-robotics/microduck_rl), cloned
beside this repository. It needs a CUDA GPU (or `--hf-jobs` on Hugging
Face) and [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh  # uv in ~/.local/bin
git clone https://github.com/pollen-robotics/microduck_rl ../microduck_rl
cd ../microduck_rl && UV_HTTP_TIMEOUT=600 ~/.local/bin/uv sync
```

This downloads about 7 GB and needs 7.8 GB in `../microduck_rl/.venv`. To remove it all, delete that folder and run
`~/.local/bin/uv cache clean`.

**On a small graphics card,** train fewer robots at once (`--env.scene.num-envs`). Measured on an RTX 3050 Ti Laptop with
4 GB, on 2026-10-25:

| Robots at once | Memory | Time per training step |
| --- | --- | --- |
| 4096 (Pollen's setting) | too much | – |
| 2048 | 2.5 GB | 3.1 s |
| 1024 | 1.3 GB | 1.9 s |

Add `--agent.logger tensorboard`; otherwise it asks for a Weights & Biases account.
