# Nonlinear sphere drag in a moving fluid

`NonlinearSphereDrag` applies the Schiller-Naumann drag relation to sphere
centers relative to a uniform fluid velocity:

    u = particle_velocity - fluid_velocity
    Re = 2*fluid_density*radius*|u|/viscosity
    force = -6*pi*viscosity*radius*u*(1+.15*Re**.687)

```python
from matterweave import NonlinearSphereDrag, evaluate

model = NonlinearSphereDrag(fluid_density=1., viscosity=.01,
                             fluid_velocity=(.2, -.1, .1))
result = evaluate(state, (model,))
print(result.forces, model.reynolds_numbers(state))
```

The expression is algebraically equivalent to the source's
-.5*Cd*rho*pi*r**2*|u|*u with Cd=24/Re*(1+.15*Re**.687). Native follows
the source correlation without a high-Re cutoff or a constant-Cd branch.
At low Re it reduces to Stokes force -6*pi*viscosity*radius*u.
A particle moving exactly with the fluid receives zero force.

## Inputs, geometry and work

fluid_density and viscosity are finite and positive. fluid_velocity has
three finite components and defaults to fluid at rest. Use consistent
mass, length and time units; no unit-style conversion is inferred.
particles=None selects all owners. Explicit IDs are distinct integers
and must exist. A sphere State with positive radii is required. Point-only
and ellipsoid States are rejected. max_atoms defaults to 1000000 and
bounds selections and their constructor iterators.

The force depends on current radius and slip velocity, with no direct
particle-mass factor. Mass determines the resulting acceleration. The
term applies no intrinsic torque, spin damping, buoyancy or gravity.
Other force/torque models can supply those effects separately.

There is no scalar potential energy. Default virial_mode='none' excludes
the external fluid from pressure, matching the source. Optional position
mode returns the full force moment about the fixed origin. It is an
external-force moment, rather than a scalar energy derivative.

`total_force(state)` sums the applied force. `dissipation_rate(state)`
returns the nonnegative power removed relative to the fluid,

    relative_dissipation = -sum(force_i dot u_i)

This differs from particle mechanical power sum(force_i dot velocity_i).
A moving fluid can accelerate a stationary particle while relative
fluid-frame dissipation is positive. A common boost applied to particle
and fluid velocities preserves the physical slip force, within stored
input precision.

## Numerical range and diagnostics

Native uses a stable speed norm and factored Reynolds powers and force
products. It avoids requiring bare speed squares, Re, Re**.687 or a drag
prefactor to fit before the final force. Factored velocity differences
also retain finite forces when opposite large particle/fluid velocities
have an unrepresentable direct difference. Positive drag terms are
combined before final rounding, including subnormal results.

Requested final forces, moments, summed force or dissipation must fit.
An unrepresentable diagnostic raises ValueError independently: a force
can fit even when its Reynolds number or extensive dissipated power cannot.
`reynolds_numbers(state)` gives full-State-order values with zero outside
selection and at zero slip; a positive value below the floating range can
round to zero. The force calculation retains its factored value instead
of dividing by that rounded diagnostic. Invalid inputs, limits, IDs or
unrepresentable requested results raise ValueError.

## Dynamics and continuation

The model is velocity-dependent, requires spheres and rejects native
energy minimization. It installs no thermostat or random force. Existing
NVE/NVT/NPT/Langevin controls and staged protocols can be combined explicitly.
The dissipative model reports no conservative extended-energy value.
Finite-sphere checkpoint formats already preserve the integration force,
including its intermediate velocity stage. Restored runs retain fluid
parameters, selection and saved force even after deleting source JSON.

For one-dimensional slip with fixed direction, b=.687,
k=6*pi*viscosity*radius/mass and a=.15*(2*rho*radius/viscosity)**b,
continuous slip magnitude has the closed solution

    u(t) = ((u0**(-b)+a)*exp(b*k*t)-a)**(-1/b)

The source-compatible explicit force schedule approaches this solution
at first order in dt. Resolving the local drag-relaxation time requires
a suitable timestep; no timestep adaptation is installed. Completed-frame
integration forces use the intermediate force-evaluation velocity, while
a fresh model evaluation uses current final velocity.

The [example run](../examples/nonlinear_sphere_drag.json) moves the fluid
past spherical particles. The
[Python example](../examples/nonlinear_sphere_drag.py) reports current
forces and fluid-relative power:

```sh
PYTHONPATH=. python3 examples/nonlinear_sphere_drag.py
PYTHONPATH=. python3 -m matterweave --input examples/nonlinear_sphere_drag.json \
  --backend numpy --pressure --checkpoint nonlinear-drag.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [viscous/nonlinear manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_viscous_nonlinear.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_viscous_nonlinear.cpp)
- [sphere integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_sphere.cpp)

Native follows positive fluid parameters, radius-based Reynolds number,
uniform fluid motion and the complete uncut correlation. Source forms
raw velocity differences, speed squares, Re and Cd before final products;
separate audits retain underflow/overflow there. Native algebraic
rearrangement and factored powers preserve finite forces. Optional moment,
force/power/Re diagnostics and bounded selections are extensions.
Source applies the fix during minimization; native energy minimizers reject
this dissipative model. Accelerated variants and RESPA were not executed.

The [archive](../benchmarks/results/nonlinear-sphere-drag/README.md)
retains matched source forces, energies, default virials and trajectories,
three range audits, 100-digit force/Re/power formulas, closed Stokes/no-slip/
nonlinear-decay checks and twelve exact fluid-frame/ensemble continuations.
The range audits establish arithmetic behavior, not empirical accuracy
of the correlation outside its physical calibration range.
