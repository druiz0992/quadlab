# 13. My algorithm doesn't work

Start at the top, and stop when you find it.

## 1. Read the error

If your controller or filter fails, the run stops and tells you where:

```text
robotlab: error: The controller MyLqr failed at 2.020 s: ValueError: matmul: ... (size 13 is different from 12)

Where:
  File "/home/me/mypkg/my_lqr.py", line 20, in update_attitude
    return K @ error
           ~~^~~~~~~

It was given:
  state.position_m = [0.     0.     1.0599]
  ...
```

In VS Code, hold Ctrl and click the file name to go to that line. The last entry
under "Where" is where it went wrong. The entries above it called it.

| Message | Usual cause |
| --- | --- |
| `matmul: ... size 13 is different from 12` | Matrices don't fit. A drone has 13 states, but only 12 errors ([why](12_dynamics.md#attitudes-and-lqr)) |
| `returned [nan ...]` | You divided by zero, took the root of a negative number, or started from `nan` |
| `a rotor can only give 0 to 8.55 N` | Limit your thrust: `np.clip(thrust, 0, context.vehicle.max_rotor_thrust)` |
| `can't be created` | A bug in `__init__`, or a wrong name in the settings file |

## 2. Test it without Gazebo

This takes a second. It calls your class with made-up inputs, and checks the results:

```python
from robotlab.testing.plugins import check_controller, check_estimator
check_controller(MyController, {"gain": 1.0})
check_estimator(MyEstimator, {})
```

A filter can also run on a recorded flight with
[`robotlab-replay`](7_experiments.md#offline-replay).

## 3. Look at the graphs

It runs, but flies badly? Compare it with the built-in controller
([`robotlab-plot`](7_experiments.md#comparing-flights-in-a-picture)):

| You see | Look at |
| --- | --- |
| It flips or drifts away at once | A wrong sign, or the wrong [rotor order](4_control.md#which-rotor-is-which) |
| It shakes | Too much gain, or [old data](4_control.md#how-old-is-the-data) |
| It always stays a bit beside the path | No integral term, for example in wind |
| It is fine on the truth, but not on the estimate | Your filter, not your controller |

For LQR and MPC, also [check your model](12_dynamics.md#check-your-model-against-a-flight).
A wrong sign there looks like a bad controller.

## 4. Record your own numbers

```python
self.context.log("lqr/error", state.sim_time_ns, error[:3], ["x", "y", "z"])
```

They appear in Rerun under `algorithms/`, and in `algorithm-debug.jsonl`. This is better
than `print`: it has the time, and you see it as a graph.

## 5. Stop inside your code

In VS Code:

1. Click left of a line number in your code. A red dot appears: a **breakpoint**.
2. Press F5. Choose **Fly a drone (my settings file)**, and give your settings file.
3. The flight stops at that line. On the left you see every value. F10 goes to the next
   line, and F5 continues.

Gazebo waits while you look, because this runs in
[lockstep](2_simulation.md#lockstep-simulation). Take your time: a pause of 40 s changed
nothing in a test.

To stop only when something is wrong, right-click the red dot, choose **Edit Breakpoint**, and
type a condition, for example `state.position_m[2] < 0.5`.

- **Drive a car** does the same on the race track.
- **Run the open test file** stops inside a test. It is the fastest, because it starts no
  simulator.
- The results go to `outputs/debug`, and the next debug run overwrites them.

The runs are in `.vscode/launch.json`. Change them as you like, for example to another
mission.
