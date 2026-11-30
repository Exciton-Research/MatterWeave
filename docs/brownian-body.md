# Brownian body translation and rotation

BrownianBodyIntegrator advances oriented ellipsoids, spherical bodies and
native mixed point/body states with body-frame translational and rotational
friction. It uses the source brownian/asphere normalized quaternion Euler
scheme, including its rotational stochastic drift:

```python
from matterweave import BrownianBodyIntegrator

integrator = BrownianBodyIntegrator(
    temperature=.01, friction=(.7, 1., 1.3),
    rotational_friction=(.3, .5, .7), seed=271828,
    rotational_temperature=.02, distribution='gaussian')
```

Use it as integrator in array_md.periodic_md with semiaxes, quaternions and
optional angular_momenta. A positive scalar friction expands to three equal
body-axis coefficients. Each coefficient must be finite and positive.
Temperatures are thermal energies (k_B=1); native zero temperature is
allowed. Rotational temperature defaults to translation temperature. No
friction, mass, inertia or geometric hydrodynamic relation is inferred.

## Body mobility and quaternion update

Let R map body coordinates to laboratory coordinates at the beginning of
the step. The deterministic laboratory drift is

    v = R diag(1/gamma_t) R^T F

Body-axis noise adds independent uniform/Gaussian components with velocity
covariance 2*T/(gamma_t*dt). That noise is rotated by the same old R.
Coordinates then receive dt*v. This orientation-dependent mobility is not
a set of independent laboratory-axis friction coefficients.

Rotation first forms a body angular increment

    delta = dt*diag(1/gamma_r)*R^T*tau + rotation_noise

The Gaussian rotation-noise variance is 2*T_rot*dt/gamma_r per active
axis. With uniform noise, use sqrt(24*T_rot*dt/gamma_r)*(U-.5). The new
quaternion is normalize(q + .5*q*(0,delta)). Translational mobility still
uses the old R, matching source order. This is normalized Euler rotation,
not the source sphere style's geometric rotation scheme.

The default distribution is uniform. gaussian uses independent standard
normals; none disables noise. Random rotation draws precede translation
draws for each selected body. Zero temperatures still consume active
specified draws, so later stages can warm an existing sequence. The
rotation normalization supplies the projection scheme's stochastic drift.
Finite-step dynamics have the scheme's ordinary discretization error.

Dimensional force, torque, time and friction products are combined before
rounding. Quaternion increments are normalized after scaling by their
largest exact component, retaining a valid unit pose when a raw squared
norm would overflow. No-op/frozen directions leave the quaternion intact.
Required coordinates, reported drift velocities and active noise amplitudes
must fit; exact-ratio square roots avoid unnecessary intermediate overflow.

## Owners, geometry and diagnostics

particles selects zero-based native rows; None follows all owners.
Unselected rows keep their positions, velocities, orientations and auxiliary
momenta. Missing rows fail even in a zero-step run. max_atoms defaults to
one million. A fixed Cell is required. Radius/omega-only spheres, NVT/NPT,
additional thermostat settings, RATTLE, custom force callbacks and contact
history are rejected. Equal semiaxes represent an oriented spherical body.

Native mixed states use three zero semiaxes for a point. Selected points
receive the same friction triplet along fixed laboratory axes, with no
rotation draws or quaternion update. This is an explicit native extension;
source brownian/asphere requires selected finite ellipsoids. Force models
such as quaternion propulsion/alignment must separately select finite
owners when points are present.

axes freezes selected translation components in laboratory coordinates,
reporting zero drift velocity there. rotation_axes selects body rotation
components, suppressing their torque increments and random draws. Both
default to three true values. rotation_axes=(False,False,True) matches the
source planar_rotation option for the tested initially planar poses. The
mask refers to body axes and does not redefine a 2D simulation. An empty
selection and fully frozen directions are valid no-ops.

Mass and inertia do not enter these overdamped pose updates. The reported
center velocity is the intended pre-rounding displacement divided by dt.
Angular momentum remains auxiliary state and is retained by this integrator,
as in source brownian/asphere; it is not replaced by a Brownian angular
velocity. Explicit end-of-step operations can still change those fields.
Kinetic/rotational kinetic energy and kinetic temperatures computed from
these stored values are diagnostics, not the specified Brownian heat-bath
temperatures or a canonical momentum ensemble. No conserved extended energy
is reported. Potential energy, forces, torques and center-force pressure
keep their existing native meanings.

## Inputs, phases and continuation

```json
{"integrator": {"style": "brownian_body", "temperature": 0.01,
                "friction": [0.7, 1.0, 1.3],
                "rotational_friction": [0.3, 0.5, 0.7],
                "rotational_temperature": 0.02, "seed": 271828,
                "distribution": "gaussian"}}
```

See the [mixed input](../examples/brownian_body.json) and
[trajectory runner](../examples/brownian_body.py). The setting selects NumPy
automatically. Native body forces, finite-body dipoles, active drives,
coordinate operations and charge dynamics retain their normal force phases.
Each step drifts from the previous cached evaluation, moves pose, applies
post-drift coordinate operations, evaluates new forces/torques, completes
charge half kicks and applies scheduled end operations. No inertial center
or angular-momentum half kick is inserted.

Complete parameters, generator state, Gaussian cache and Brownian step count
are embedded with ordinary physical body checkpoint fields. Restart rebuilds
the registered algorithm without callbacks or the original input. Protocol
stages retain the random phase for the same body algorithm and seed while
allowing dt, friction, temperatures, distribution, groups and masks to
change. A changed seed explicitly resets the sequence. Duplicate boundary
frames remain visible. On leaving Brownian body motion, the next integrator
inherits the stored velocities and auxiliary momenta; no new inertial
momentum distribution is assigned.

Internal state uses the reserved algorithm name matterweave.brownian-body-v1
and the existing portable integration/body checkpoint schemas. Python Random
is used natively; source uses Marsaglia, so stochastic paths are compared
through their laws, not pointwise equality. Consistent scalar types in the
body path preserve exact energy as well as physical/random continuation
at the restart frame.

## References and validation

At source revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_brownian.rst),
[asphere implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian_asphere.cpp) and
[coefficient/RNG base](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian_base.cpp).
The source orientation is updated before positions, while retaining its
old rotation matrix for translational mobility. Its angular momentum is
not integrated. Native point rows and zero-temperature values extend the
source restrictions explicitly; no radius-only sphere/geometric or arbitrary
source-script compatibility is claimed.

[Raw evidence](../benchmarks/results/brownian-body/README.md) records 192
matched source trajectories and 1728 frames over bodies, spherical bodies,
mixed finite selections, fields/active drives, cell geometry, friction,
planar masks, groups and timesteps. Forty-eight independent controls include
100-digit quaternion/mobility/noise recurrences and closed constant-axis
normalized-Euler solutions. Eight diffusion controls each use 512 bodies
for 64 steps, checking translational diffusion and both planar/S2 orientation
correlations. The comparison includes a stated finite-step projection-bias
bound. Native mixed-point motion, charges, coordinate control, carried/
reseeded protocols and range cases are checked separately. All 235 full
physical/random checkpoint continuations are exact.
