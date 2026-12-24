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
| `algorithms` | `controller`, `controller_options`, `control_state_source` (`truth` or `sensors`) |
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

With `control_state_source: "sensors"` you don't get the true pose. Angles beyond the limits are cut off and counted
in `limited_commands`.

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
and gives the new joint angles. The policy file must list the same joints in the same order as the robot.

Options: `policy_path`, `action_scale`, and `twist` with `twist_after_s` for a constant walking command without a
keyboard.

**Result** (2026-10-25, `velstand.onnx`): it stands, and walks without falling, but slowly: 0.1 m/s when told 0.3 m/s,
and not at all when told 0.15 m/s. The likely reason is the simple motor model; Pollen trained with a more exact one.
With `control_state_source: "sensors"` it falls after 2.7 s.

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
