# Cundall force and torque damping

`CundallDamping` modifies explicitly supplied sphere forces and torques in
State order. Apply it after calculating the terms to be damped:

```python
from matterweave import CundallDamping, evaluate

base = evaluate(state, potentials, virial=True)
response = CundallDamping(.8, .5).apply(state, base.forces, base.torques)
print(response.forces, response.torques, response.removed_power)
```

The convenience function `cundall_damping(state, forces, torques=None,
gamma_linear=.8, gamma_angular=.8, **options)` returns the same
`CundallResponse`. Omitted torques are zero. Both returned arrays contain
all owners in their original order, including unchanged unselected owners.
The operation leaves State, supplied arrays, energies and virials untouched.
Use the same class in an ordered native sequence for
[run files and dynamics](cundall-dynamics.md). The snapshot call itself
installs no integration schedule or thermostat.

## Component rule and work

For each selected Cartesian component,

    F_new = F * (1 - gamma_linear * scale * sign(F*v))
    T_new = T * (1 - gamma_angular * scale * sign(T*omega))

The sign is +1 at an exactly zero product, matching the implementation.
Positive gamma*scale removes mechanical power. Signed finite coefficients
and scales are allowed, as in the source parser; negative products add
mechanical power. Values above one can reverse an aligned force. Damping
is based on force direction and velocity direction, rather than a viscous
coefficient multiplying velocity magnitude. The component rule depends on
the coordinate basis and on the chosen inertial velocity frame.

`response.damping_power` is the ideal correction's removed power:

    sum(gamma_linear * scale * abs(F[k]*v[k]))
      + sum(gamma_angular * scale * abs(T[k]*omega[k]))

`response.removed_power` measures the change from the returned rounded
arrays, sum((F-F_new)*v + (T-T_new)*omega). These can differ when a correction
is too small to change a stored component. Positive values mean mechanical
power is removed; negative values mean it is added. At zero velocity a
component can change while contributing zero instantaneous power.

The operation has no associated scalar potential energy or pressure
contribution. A caller retaining a base evaluation's energy/virial must
understand that the damped forces are no longer its energy gradient.
Changing the order changes which forces are damped: adding gravity or a
drive after this operation leaves that later contribution undamped.

## Selection, scaling and bounds

A sphere State with radii and angular velocities is required, including
for zero coefficients and empty selection. particles=None selects all
owners; explicit distinct IDs must exist. response.ids records selected
IDs in State order. Arrays require one finite three-component vector per
owner. Invalid shapes, booleans and nonfinite components are rejected.

Use type_scales=((type,ratio),...) for a table with default ratio one.
Duplicate types are rejected. Alternatively scale can be a finite scalar
or a bounded expression. Expressions support the same step, coordinate,
velocity, material, charge and radius inputs and named parameters as
[sphere rotational drag](sphere-rotational-drag.md). Use s for global step;
x/y/z are primary-cell coordinates and xu/yu/zu are supplied unwrapped
positions. Scale expressions are evaluated only for selected owners when
at least one coefficient is nonzero. Both zero coefficients skip them.

max_atoms defaults to 1000000 and bounds full arrays and selected IDs.
max_operations defaults to 10000000 and bounds six component corrections
plus expression instructions per selected owner. Constructor and vector
iterators are consumed with explicit limits. All returned force/torque
components and both power diagnostics must fit finite floating values;
unrepresentable requested results raise ValueError.

Coefficient products and component subtraction are exact products of the
stored inputs until each final component is rounded once. Power sums use
exact products through cancellation. Sign comparisons avoid multiplying
F*v, so a tiny negative product cannot underflow to negative zero and
reverse the decision. These arithmetic choices can differ from source
intermediate rounding, including near gamma*scale=1.

## Source references and validation

Run the [Python example](../examples/cundall_damping.py):

```sh
PYTHONPATH=. python3 examples/cundall_damping.py
```

The [validation archive](../benchmarks/results/cundall-damping/README.md)
contains matched source snapshots and explicitly scheduled NVE trajectories,
three separate arithmetic audits, 100-digit force/torque/work checks and a
closed constant-force/constant-torque trajectory. Trajectory checks use an
explicit evaluation callback that damps chosen base terms; the snapshot call itself does not register an integrator callback.
Ordered native integration has a [separate archive](cundall-dynamics.md).

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [damping/cundall manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_damping_cundall.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_damping_cundall.cpp)
- [sphere integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_sphere.cpp)

Native follows component signs, zero-product handling, group selection and
signed type/particle scaling. Explicit ordering, power diagnostics, bounded
inputs and exact intermediate products are extensions. Source parses
signed coefficients despite the manual's descriptive [0,1] interval;
source also evaluates variable scales with zero coefficients. Accelerated
variants, RESPA and damped minimizers were not executed. Energy-gradient
minimization is not implied by this force correction.
