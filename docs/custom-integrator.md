# Custom integration with saved state

`CustomIntegrator` plugs two Python functions into the single-node NumPy
simulation loop. The engine owns force evaluation, neighbor maintenance,
frames, pressure measurements, and checkpoint files. Your functions own the
position and velocity updates and any evolving algorithm state.

Pass the object as `integrator=` to `periodic_md` or `periodic_lj`.
Both hooks receive an `IntegrationContext` and a fresh JSON-decoded state.

| Hook | Return value | Invocation |
| --- | --- | --- |
| `initial_integrate(context, state)` | `(positions, velocities, state)` | Before evaluating forces at the new positions. |
| `final_integrate(context, state)` | `(velocities, state)` | After evaluating forces at the new positions. |

The context contains read-only `positions`, `velocities`, and `forces` arrays
of shape `(N, 3)`, `masses` of shape `(N, 1)`, `box` of shape `(3,)`, the
positive timestep `dt`, and the absolute destination `step`. Coordinates are
unwrapped. The initial hook sees the previous completed state. The final hook
sees the initial hook's positions and intermediate velocities together with
the newly evaluated forces. Hooks run only when advancing a step.

The following implements velocity Verlet with a saved step counter.

```python
from matterweave import CustomIntegrator
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint, restart

def initial(context, state):
    v = context.velocities + 0.5*context.dt*context.forces/context.masses
    return context.positions + context.dt*v, v, state

def final(context, state):
    v = context.velocities + 0.5*context.dt*context.forces/context.masses
    state["completed_steps"] += 1
    return v, state

integrator = CustomIntegrator("my-verlet-v1", initial, final,
                              {"completed_steps": 0})

def trap(x, box):
    return 0.5*(x*x).sum(), -x

terms = {"trap-k1": trap}
for frame in periodic_md([[1., 0., 0.]], [[0., 0., 0.]], (8.,)*3,
                         dt=.01, steps=50, integrator=integrator,
                         extra_potentials=terms):
    pass
save_checkpoint("oscillator.npz", frame)
for frame in restart("oscillator.npz", steps=50, integrator=integrator,
                     extra_potentials=terms):
    pass
```

A runnable version and a reproducible harmonic/LAMMPS benchmark are included
in the repository. [Example](../examples/custom_integrator.py) and
[benchmark](../benchmarks/custom_integrator.py)

## State and restart

Use JSON objects with string keys, lists, finite numbers, strings, booleans,
and null for state. The engine snapshots the initial state when constructing
the integrator and serializes returned state after each hook. Each new run
starts with its own decoded copy. Arrays returned by hooks are validated and
copied. The state recorded in `frame.integrator_state` is immutable JSON text;
use `json.loads(frame.integrator_state)` to inspect it.

Version 9 checkpoints save the integrator name and the state of the last
completed step. Supply an integrator with the same name to `restart`.
The saved state overrides its initial state. Choose a name that identifies
the algorithm version and any parameters captured by the functions.
Checkpoint loading validates the name; consistency of the supplied Python
functions and their parameters remains the caller's responsibility. Keep all
evolving information, including any random-generator state, in returned
state so it can be restored. Exceptions stop iteration, and previously saved
checkpoints retain their completed state.

## Numerical scope

This interface supports fixed orthorhombic periodic cells with one force
evaluation between the hooks. It has exclusive control of integration, so
combining it with `thermostat=` or `npt=` raises an error. Pressure uses the
final velocities and conservative virial. Custom force functions must provide
virials when pressure is requested. Custom integrators are supplied through
the Python API. The CLI reports the required integrator name if asked to
resume one of these checkpoints.

The hook placement follows LAMMPS's initial and final integration phases.
The example implements the same velocity-Verlet update as `fix nve`, in
MatterWeave's reduced units. [LAMMPS fix nve manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve.rst)
and [source implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve.cpp)
