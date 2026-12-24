# 12. Dynamics models

A **dynamics model** is a set of formulas that say how a robot moves: "with this
state and these inputs, this is how fast everything changes". Many controllers
need one: LQR, MPC, trajectory planning.

You write the formulas once. RobotLab then gives you:

- the derivatives (Jacobians and second derivatives), without working them out by hand;
- simulation steps;
- the formulas as limits for an optimisation;
- a check against a real Gazebo flight.

RobotLab has **no** LQR, MPC, or planner. Those are yours to write.

The derivatives come from [CasADi](https://web.casadi.org). Install it once:

```bash
pip install -e '.[control]'
```

## Your first model

A pendulum with a motor. The state is its angle and its turn rate, and the input is the
motor torque:

```python
import casadi as ca
from robotlab.dynamics import DynamicsModel

def formula(x, u):
    return {
        "angle": x.rate,
        "rate": (u.torque - 4.905 * ca.sin(x.angle)) / 0.25,
    }

model = DynamicsModel({"angle": 1, "rate": 1}, {"torque": 1}, formula)
```

- The two dictionaries name each part, and say how many numbers it has. A position is
  `{"position": 3}`.
- The formula returns **the rate of change of every state**.
- Use CasADi's functions (`ca.sin`, `ca.cross`, `ca.vertcat`), not NumPy's.

The complete example is `dynamics/examples/pendulum.py`.

## What you can ask

| Call | You get |
| --- | --- |
| `model.derivative(x, u)` | How fast each state changes |
| `model.linearize(x, u)` | The matrices A and B (the Jacobians) |
| `model.linearize_error(x, u)` | A and B with three numbers for an attitude ([why](#attitudes-and-lqr)) |
| `model.second_derivatives(x, u)` | The Hessians, one matrix per state |
| `model.step(x, u, dt_s)` | The state a moment later |
| `model.state(angle=0, rate=1)` | One vector from named parts |
| `model.split(x)` | Named parts from one vector |
| `model.function`, `model.step_function(dt_s)` | The same as CasADi functions, for an optimisation |

Numbers go in and out as NumPy vectors.

**Example:** `model.linearize([3.14159, 0], [0])` describes the pendulum standing up. A has
+19.62 in the lower left corner. The plus means: a small tilt makes it fall further.

## With an optimisation

An optimisation searches for the best inputs. Your model tells it what is possible.
This finds the smallest torques that bring the pendulum to 0.5 rad in 1 s:

```python
step = model.step_function(0.05)
problem = ca.Opti()
x, u = problem.variable(2, 21), problem.variable(1, 20)
for k in range(20):
    problem.subject_to(x[:, k + 1] == step(x[:, k], u[:, k]))   # obey the model
problem.subject_to(x[:, 0] == [0, 0])                           # start
problem.subject_to(x[:, 20] == [0.5, 0])                        # goal
problem.subject_to(problem.bounded(-3, ca.vec(u), 3))           # motor limit
problem.minimize(ca.sumsqr(u))
problem.solver("ipopt")
torques = problem.solve().value(u)
```

An MPC solves such a problem again at every tick, from the newest state. IPOPT is a
general solver and not fast: about 70 ms for a drone looking 1 s ahead, in one test. In
[lockstep](2_simulation.md#lockstep-simulation) Gazebo waits, so you can start with it.

## The drone model

`dynamics/multirotor.py` describes any drone from the settings. In a controller:

```python
from robotlab.dynamics.multirotor import multirotor_model

class MyController:
    def __init__(self, context, options):
        self.model = multirotor_model(context)
```

| Part | Meaning |
| --- | --- |
| State `position`, `velocity` | World axes (m, m/s) |
| State `attitude` | Quaternion x, y, z, w, body to world |
| State `body_rates` | Turn rates in body axes (rad/s) |
| Input `rotor_thrust` | Newtons per rotor, in the [usual order](4_control.md#which-rotor-is-which) |

It has thrust, gravity, inertia, and **rotor drag**: a propeller that moves sideways is
pushed back. The propellers sit above the body, so this push also tilts the drone.

It leaves out the motor delay (20 to 30 ms), body drag, wind, ground effect, battery, and
payload. To add something, copy the file and change the formulas.

### Attitudes and LQR

A quaternion has four numbers, but a drone can turn in only three ways. So the plain A
matrix (13 × 13) has a direction that no rotor can influence, and LQR fails on it.

`linearize_error` solves this. It describes the attitude *error* as a small rotation about
the body's x, y, and z axes, which gives a 12 × 12 matrix. In your controller, compute that
error with
`(Rotation.from_quat(wanted).inv() * Rotation.from_quat(actual)).as_rotvec()`.

For your own model, name the quaternions: `DynamicsModel(..., quaternions=("attitude",))`.
`dynamics/rotation.py` has the formulas for them.

## Check your model against a flight

A wrong sign in the model looks like a bad controller. So check the model first:

```bash
robotlab --headless --control-mode rotor-thrust \
  --drone configs/missions/figure_eight.json \
  --drone configs/algorithms/record_model_check.json \
  --drone configs/control/lockstep.json --duration 20 --output outputs/model-flight
robotlab-check-model outputs/model-flight
robotlab-check-model outputs/model-flight --model mypkg.my_model:my_model
```

`my_model` is a function that gets the `context` and returns your `DynamicsModel`.

The flight is cut into pieces of 0.1 s (`--window`). In each, the model starts at the true
state and gets the true thrust. Then its change is compared with the real change:

```text
state         axis      change     error   corr.  verdict
velocity      x         0.0484    0.0005    1.00  good
body_rates    x         0.0106    0.0015    0.99  good
```

| Verdict | Meaning |
| --- | --- |
| `good` | The error is at most 20% of the real change |
| `inaccurate` | The error is larger: something is missing, or a number is wrong |
| `wrong sign?` | The model moves the opposite way |
| `hardly moved` | This flight says nothing about this axis. Fly something else |

- Use the names of the drone model for your states and inputs. Your model may have fewer
  states: `attitude` can also be an input, for example.
- The thrust already includes the motor delay, so the check does not blame your model for it.
- Battery, ground effect, and payload are not in that thrust.
- Only drone flights can be checked.

**Example:** without rotor drag, the drone model had errors in the tilt rates of five times
the real change. With it, 14%. In gusty wind the check says `inaccurate`, and it is right:
the model has no wind.

## Files

| File | Does |
| --- | --- |
| `dynamics/model.py` | `DynamicsModel`: formulas in, numbers and derivatives out |
| `dynamics/rotation.py` | Quaternion formulas |
| `dynamics/multirotor.py` | The drone |
| `dynamics/examples/pendulum.py` | The pendulum |
| `dynamics/flight_check.py` | Compares a model with a flight |
| `experiments/harness/model_check.py` | Reads the flight from a run folder |
