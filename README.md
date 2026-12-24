# RobotLab

RobotLab is a simulation lab on your own computer. You write an algorithm that
estimates where a robot is, or that controls it. RobotLab simulates the robot
and its sensors, runs your algorithm, shows what happens, and gives you a
score.

| Robots | Simulated in |
| --- | --- |
| Drones: four or more rotors, and a quadplane that flies like a plane | Gazebo |
| Rover, race car, and tractor ([8 Ground vehicles](docs/8_ground_vehicles.md)) | Gazebo |
| Two-legged robots ([9 Bipeds](docs/9_bipeds.md)) | MuJoCo |

The sensors have realistic noise, delays, and faults. The vehicles are
plausible but simplified: they are not copies of real products.

## Quick start

Do this once in every new terminal, from the project folder:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
```

**Watch a drone** fly a waypoint, in Gazebo and Rerun:

```bash
robotlab --duration 20 --output outputs/waypoint
```

**Fly it yourself.** Click the small keyboard window first, then use the
[keys below](#keyboard-controls):

```bash
robotlab --keyboard --headless --scene worlds/circuit.json --output outputs/keyboard
```

**Drive a car** in a race against three others:

```bash
robotlab --robot car --keyboard --headless --scene worlds/race_circuit.json \
  --config configs/scenarios/race_opponents.json --output outputs/race
```

**Race a drone** through gates against three others. The race starts when you
fly forward:

```bash
robotlab --keyboard --headless --scene worlds/drone_race.json \
  --drone configs/scenarios/drone_race.json --output outputs/drone-race
```

**Watch a recording** again:

```bash
rerun outputs/keyboard/flight.rrd
```

Gazebo shows the simulated world. Rerun shows the recording: the path, sensors,
and graphs. `--headless` hides Gazebo; with `--keyboard`, Rerun still opens.

## Where to go next

| I want to... | Read |
| --- | --- |
| **Write my first filter** | [10 Your first filter](docs/10_first_filter.md) |
| Find a command for a robot, sensor, or fault | [11 Command list](docs/11_commands.md) |
| Write or tune an estimator | [5 Estimation](docs/5_estimation.md) |
| Write or tune a drone controller | [4 Control](docs/4_control.md) |
| Describe a robot's motion as formulas, for LQR or MPC | [12 Dynamics models](docs/12_dynamics.md) |
| Compare algorithms, and read the scores | [7 Experiments](docs/7_experiments.md) |
| **Find out why my algorithm doesn't work** | [13 Debugging](docs/13_debugging.md) |
| Compare flights in one picture | [7 Experiments](docs/7_experiments.md#comparing-flights-in-a-picture) |
| Look up a setting | [3 Configuration](docs/3_configuration.md) |
| Understand the code | [1 Overview](docs/1_overview.md), then [2 Simulation](docs/2_simulation.md) |
| See what is planned | [6 Roadmap](docs/6_roadmap.md) |

Rules for changing the code are in [AGENTS.md](AGENTS.md).

## Installation

You need Python 3.12 or newer. For drones and wheeled robots you also need
Gazebo Harmonic with Python bindings for the same Python version (here: from
ROS Jazzy). pip does not install Gazebo. Keyboard control needs `python3-tk`
and a desktop.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,gazebo,mujoco,policies,control]'
```

`mujoco` and `policies` are only for two-legged robots, and `control` only for
[dynamics models](docs/12_dynamics.md). `'.[dev]'` alone is
enough for the unit tests and for generating worlds. Run the install again
after updating the project.

### Gazebo plugins

In a **lockstep** run Gazebo waits for Python at every step, so the same command
always gives the same flight. This needs a small plugin. A second one keeps long
drone flights with body drag or wings fast. Build both once, and again after
updating the project:

```bash
source /opt/ros/jazzy/setup.bash
robotlab-build-plugins
```

It needs cmake, g++, and the Gazebo development files from ROS Jazzy. Without
them lockstep still works, but on a busy computer runs can differ
([details](docs/2_simulation.md#lockstep-simulation)).

## Keyboard controls

Click the **RobotLab — keyboard flight** window and keep it focused.

| Key | Action |
| --- | --- |
| ↑ / ↓ | Forward / backward at 1 m/s along the heading |
| ← / → | Turn counterclockwise / clockwise at 0.7 rad/s |
| Q / A | Climb / descend at 0.6 m/s (descent stops 0.4 m above ground) |
| Release keys or lose focus | Brake and hover |
| Escape or close window | Stop and save |
| 1–8 | Toggle effects: motor stop, damaged propeller, wind, GPS blackout, GPS multipath, gyro bias step, flying object circling the drone, payload drop/pickup ([details](docs/4_control.md#keyboard-effect-toggles)) |
| 9 / 0 | Battery: drain one step / refill to full (needs a battery) |
| [ / ] | Ambient temperature −/+ 10 °C; battery pack and IMU follow at once (needs `battery.thermal` or `sensors.imu.temperature`) |
| W / S | Winch: lower / raise a tethered payload's hook (held) |

The drone starts airborne at (0, 0, 1) m. Closing Gazebo itself ends the run
with an error; use Escape to finish cleanly. Wheeled robots open a driving
window instead ([keys](docs/8_ground_vehicles.md#keyboard)).

## Options

`robotlab`, `robotlab-gazebo`, and `python -m robotlab` are the same command.
Run it from the project folder, and use a new `--output` folder every time:
an existing one is overwritten.

| Option | Default | Meaning |
| --- | --- | --- |
| `--scene PATH` | `worlds/training.json` | JSON scene used to generate the world SDF |
| `--world PATH` | – | Use a world saved from Gazebo instead of generating one (no `--drone` or `--keyboard`) |
| `--drone PATH`, `--config PATH` | built-in | JSON configuration; repeat to layer files, later ones overriding earlier ([combining files](docs/3_configuration.md#combining-files)) |
| `--robot {multirotor,rover,car,tractor}` | `multirotor` (or `robot.kind` from `--config`) | Robot type; wheeled kinds load their preset ([8 Ground vehicles](docs/8_ground_vehicles.md)) |
| `--output DIR` | `outputs/gazebo` | Directory for the world and run artifacts |
| `--duration S` | 20 (keyboard: 3600) | Mission length in simulation seconds |
| `--keyboard` | off | Fly with arrows and Q/A using the per-rotor thrust controller (wheeled robots: drive); opens Rerun |
| `--control-mode {velocity,rotor-thrust}` | `velocity` | `velocity`: Gazebo native controller to `--target`. `rotor-thrust`: Python controller holds the initial pose |
| `--target X Y Z` | `3 0 2` | Waypoint in metres (velocity mode only) |
| `--headless` | off | Gazebo server only, no Gazebo GUI |
| `--rerun` | off | Open live Rerun even with `--headless` (automatic with `--keyboard`) |
| `--no-recording` | off | Do not write `flight.rrd` (needs `--headless`, without `--rerun` or `--keyboard`): faster, same results |
| `--render-sensors` | off | Enable camera and GPU lidar (needs working graphics/EGL) |
| `--generate-only` | off | Write `world.sdf` and `drone-resolved.json`, then exit |
| `--edit` | off | Open the world paused in Gazebo for editing, no mission |

Which windows open:

| Options | Gazebo | Rerun | Keyboard window |
| --- | --- | --- | --- |
| none | yes | yes | no |
| `--headless` | no | no | no |
| `--headless --rerun` | no | yes | no |
| `--headless --keyboard` | no | yes | yes |

## Results

Each run writes its results to the `--output` folder. The most useful files:

| File | Contents |
| --- | --- |
| `summary.json` | What happened. **Look at `health` first:** `ok`, `warning`, or `failed` |
| `metrics.json` | The scores of your estimator and controller |
| `flight.rrd` | The Rerun recording |
| `telemetry.jsonl` | The true path |
| `estimates.jsonl` | Your estimator's output |
| `commands.jsonl` | The motor or wheel commands |
| `gazebo.log` | Gazebo's messages, for when something goes wrong |

[2 Simulation](docs/2_simulation.md#run-artifacts) lists all files.

Ctrl-C stops a run safely: the results are saved and Gazebo is closed. The
command then exits with 130 (143 after SIGTERM); a failed run exits with 1.

## Tests

```bash
source .venv/bin/activate
black --check src tests && mypy
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

The first line checks the formatting and type hints, the second runs the unit
tests (about 3 minutes). `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` keeps ROS's own
test plugins out. GitHub runs the same checks on every push to `main` and on
every pull request, without Gazebo.

Tests that need Gazebo or a desktop are skipped unless you ask for them:

```bash
source /opt/ros/jazzy/setup.bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
ROBOTLAB_TEST_GAZEBO=1 python -m pytest -q tests/integration/test_gazebo_regression.py  # drones, 2 min
ROBOTLAB_TEST_GAZEBO=1 python -m pytest -q tests/integration/test_gazebo_wheeled.py     # wheeled robots
ROBOTLAB_TEST_GAZEBO=1 python -m pytest -q tests/integration/test_gazebo_manual.py      # keyboard controller
ROBOTLAB_TEST_GAZEBO=1 python -m pytest -q tests/integration/test_gazebo_ekf.py         # EKF in real time
ROBOTLAB_TEST_GAZEBO=1 python -m pytest -q tests/integration/test_gazebo_realtime.py    # is this computer fast enough?
ROBOTLAB_TEST_GUI=1 python -m pytest -q tests/integration/test_keyboard_window.py       # keyboard window
```

Run the first two after changing the mission loop, physics, sensors, or Gazebo
settings: they compare many verified numbers with new flights. Add
`ROBOTLAB_TEST_GAZEBO_SLOW=1` for the full quadplane mission (17 minutes).
