# Viscous sphere-spin drag

`SphereRotationalDrag` applies a torque proportional to each selected
sphere's angular velocity:

    torque_i = -gamma*scale_i*omega_i
    removed_power = sum(gamma*scale_i*|omega_i|**2)

```python
from matterweave import SphereRotationalDrag, evaluate

model = SphereRotationalDrag(.1, type_scales=((1, .5), (3, 2.)))
result = evaluate(state, (model,))
print(result.torques, model.dissipation_rate(state))
```

The model applies no center force, potential energy or virial. Positive
coefficient products drain spin energy; negative products amplify it.
Finite signed gamma and scale values follow the source implementation's
accepted inputs. Gamma has torque/angular-velocity units, which require
explicit conversion when using a unit system beyond native reduced units.

## Scaling and selection

Default scale is one. type_scales supplies distinct positive particle
Type/ratio rows; unspecified types use one. Alternatively scale is a finite
scalar or a bounded mathematical expression. A type table and a particle
scale are mutually exclusive. Numeric constant scaling is a convenience
equivalent to the same constant atom-style source scale.

Expression inputs include s (global step), radius, mass, type, native
zero-based id, q, wrapped x/y/z, raw xu/yu/zu and vx/vy/vz. Named finite
parameters, constants and mathematical functions follow the
[torque expression convention](torque-fields.md). radius is the current
sphere radius. s measures steps rather than elapsed physical time;
explicit dt parameters can represent fixed-timestep time functions.

```python
model = SphereRotationalDrag(.1, scale='factor*radius^3*(1+.01*s)',
                             parameters=(('factor', 2.),))
```

particles=None selects all current owners; explicit IDs must be distinct
and known. A sphere State with angular velocities and positive radii is
required, including for zero gamma. Ellipsoids and point-only States are
not supported. Empty selection is inactive. max_atoms defaults to 1000000
and bounds selected IDs and type-scale rows/iterators. Type rows are
bounded to two entries before validation.

Expressions have at most 32768 characters and 8192 operations, with at
most 256 bounded parameters. max_operations defaults to 10000000 and
bounds active count times expression instruction count. Zero gamma skips
scale evaluation and its work, including a scale singularity; malformed
formulas/parameters are still rejected during construction. Invalid
inputs, exceeded limits or unrepresentable requested torque/power raise
ValueError.

Dimensional multiplication combines gamma, scale and angular velocity
without first rounding gamma*scale. The latter product can overflow or
underflow while final torque and removed power remain finite. Reported
power is positive for energy removal and negative for active spin drive.
`total_torque(state)` sums currently applied torques separately from
`dissipation_rate(state)`.

## Dynamics, integration and restart

The model composes with other force and torque terms, including prescribed
intrinsic torque. Sphere spin evolves through the existing velocity-Verlet
force schedule. Cached drag torque is evaluated using the intermediate
angular velocity before the final half kick. The reported integration
torque can therefore differ from a new force evaluation on the completed
frame's angular velocity. Binary continuation preserves the cached torque.

For one isolated sphere with inertia I=.4*m*r**2, constant coefficient
lambda=gamma*scale, c=lambda*dt/I and initial omega0, the source-compatible
discrete update after n>=1 steps is

    omega_n = (1-c/2)**2*(1-c)**(n-1)*omega0

It approaches omega(t)=omega0*exp(-lambda*t/I) at first order in dt.
The asymptotic damping recurrence requires 0<c<2 for decay; resolving the
spin-relaxation time requires a suitably smaller timestep. No automatic
coefficient clipping or timestep adjustment is applied. Negative lambda
represents deliberate growth.

The native model is marked velocity-dependent and dynamics-only. Energy
minimization rejects it. Sphere trajectory output omits a conservative
extended-energy value for this dissipative model. No thermostat or random
spin forcing is installed; existing ensembles can be combined explicitly.
JSON, staged protocols and checkpoints retain scales, parameters, selected
IDs and cached torques even after deleting the source JSON.

The [example run](../examples/sphere_rotational_drag.json) damps sphere spin:

```sh
PYTHONPATH=. python3 examples/sphere_rotational_drag.py
PYTHONPATH=. python3 -m matterweave --input examples/sphere_rotational_drag.json \
  --backend numpy --pressure --checkpoint spin-drag.npz
```

The [Python example](../examples/sphere_rotational_drag.py) reports initial/
final rotational energy, current torque and instantaneous removed power.

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [viscous/sphere manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_viscous_sphere.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_viscous_sphere.cpp)
- [sphere integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_sphere.cpp)

Native follows torque -gamma*scale*omega, signed coefficients, source
per-type defaults and the explicit integration schedule. Source combines
gamma*scale before omega; separate audits retain coefficient product
overflow/underflow that native avoids. Source evaluates an atom scale even
when gamma is zero and rejects a singular formula; native treats zero
gamma as inactive. Source repeated type scales overwrite earlier entries;
native requires unique type rows. Source scale variables support a larger
input-script language; native uses explicit bounded State expressions.

Source applies its drag in minimization and recommends only damped
nonconservative minimizers. Native's energy minimizers reject it. Source
reports no separate global torque or power quantity; native diagnostics
are explicit extensions. Accelerated variants and RESPA were not run.

The [archive](../benchmarks/results/sphere-rotational-drag/README.md)
retains matched source static torques and driven/damped spin trajectories,
four separate audits, 100-digit discrete spin/power results, continuous
limit and energy-derivative checks, and twelve exact scaling-mode/ensemble
continuations using saved integration torque.
