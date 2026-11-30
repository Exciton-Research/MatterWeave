# Brownian spherical directors

BrownianSphereIntegrator advances spherical centers and a permanent body
vector under isotropic translational and rotational friction. It supports
both source brownian/sphere rotation schemes:

```python
from matterweave import BrownianSphereIntegrator

integrator = BrownianSphereIntegrator(
    temperature=.01, friction=.7, rotational_friction=.4,
    seed=271828, rotational_temperature=.02,
    distribution='gaussian', rotation_style='geometric')
```

Use equal positive semiaxes and a quaternion for each selected sphere in
array_md.periodic_md. The body vector director defaults to (1,0,0). Its
nonzero finite components specify a direction; its magnitude has no role.
World orientation is R(q)*director, normalized. DipoleField and active
models can use the same body direction, with their own physical moment or
force magnitude. Unselected owners, including native zero-semiaxes points,
retain position, velocity, pose and auxiliary momentum. Selected points
and ellipsoids with unequal semiaxes are rejected, including at step zero.

## Translation and director updates

The intended laboratory center velocity is F/gamma_t plus independent
noise of variance 2*T/(gamma_t*dt). Positions receive dt*v. Mass does not
enter this overdamped drift. friction and rotational_friction are finite
positive scalar coefficients; equal triplets are also accepted. No
hydrodynamic relation to radius is inferred. Temperatures are thermal
energies with k_B=1; zero is supported natively. Rotational temperature
defaults to the center temperature.

Let u be the current unit world director and let

    delta = dt*tau/gamma_r + rotational_noise

The rotational Gaussian noise variance is 2*T_rot*dt/gamma_r on each
active laboratory axis. Uniform draws use sqrt(24*T_rot*dt/gamma_r)*(U-.5).
For geometric motion in three dimensions, subtract the parallel component:

    turn = delta - (delta.u)*u
    u_new = cos(|turn|)*u + sin(|turn|)*(turn/|turn| cross u)

Zero turn leaves the pose intact. The projection scheme instead uses

    u_new = normalize(u + delta cross u)

These are distinct finite-step schemes. For a constant transverse torque,
the geometric angular increment is dt*tau/gamma_r, while projection gives
atan(dt*tau/gamma_r). Parallel torque has no director effect. There is no
additional angular-momentum kick or inertial torque integrator.

The native quaternion stores the rotation that produces this director
update. Geometric motion uses its tangent rotation. Projection uses the
shortest rotation between the old and new directors, with angle atan of
the transverse increment. This specifies a lift of a director into a full
body pose: source brownian/sphere stores only a dipole and has no comparable
body twist. Models sensitive to other body axes use this native convention.
The anisotropic [body Brownian](brownian-body.md) integrator uses a different
normalized quaternion Euler scheme.

## Planar motion, noise and range

planar_rotation defaults to false. When true, only the laboratory z noise
component is drawn. The geometric scheme rotates about laboratory z,
retaining the director's out-of-plane component. Matching source behavior,
the projection scheme still includes all deterministic torque components;
transverse applied torque can move its director out of the plane. This
source convention is covered explicitly by a regression and matched
trajectories. It is not a general 2D cell or force constraint.

axes selects the three laboratory translation components. Frozen components
report zero drift velocity and retain their coordinates. Rotation draws
precede translation draws for each selected sphere; translation draws use
all three components when any translation axis is enabled. None disables
noise, uniform is the default, and gaussian uses standard normals. Active
zero-temperature draws are still consumed. An empty selection consumes no
draws. max_atoms defaults to one million.

Exact rational products combine torque, force, friction and timestep before
rounding. Projection can handle transverse angular increments beyond the
floating-point range because its finite angle is bounded by pi/2.
Geometric rotation requires a representable finite total angular increment;
scaled norms avoid overflow from squaring a large representable increment.
Trigonometric phase for very large angles has ordinary floating-point
argument precision. Positions, drift velocities and active noise amplitudes
must be representable.

Center velocities are displacement diagnostics, not canonical Maxwell
momenta. Auxiliary angular momenta are retained, as source sphere rotation
does not integrate inertial angular velocity. Kinetic energies and kinetic
temperatures are therefore not Brownian bath-temperature estimators. No
conserved extended energy is reported. Existing potential-energy, torque,
force and center-force pressure conventions apply.

## Run files and exact continuation

```json
{"integrator": {"style": "brownian_sphere", "temperature": 0.01,
                "friction": 0.7, "rotational_friction": 0.4,
                "rotational_temperature": 0.02, "seed": 271828,
                "distribution": "gaussian",
                "rotation_style": "geometric",
                "planar_rotation": false, "director": [1, 0, 0]}}
```

See the [input](../examples/brownian_sphere.json) and
[trajectory runner](../examples/brownian_sphere.py). The CLI automatically
selects NumPy. A fixed cell and exclusive integration control are required;
NVT, NPT, another thermostat, RATTLE and radius/omega-only geometry are
rejected. Native forces, post-drift coordinate operations, dynamic charges
and scheduled end operations retain their existing phases.

The reserved algorithm matterweave.brownian-sphere-v1 embeds its complete
parameters, random generator, cached Gaussian and step counter with body
physical state and cached force/torque evaluation. Restart reconstructs it
without the input or callbacks. Same-algorithm, same-seed protocol changes
carry the random phase across changed temperature, timestep, friction,
scheme, direction, group and masks. A changed seed resets it explicitly.
Other Brownian algorithms retain separate phase identifiers. Existing
point and body checkpoints keep their original numerical conventions.

## References and validation

The source references at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026) are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_brownian.rst),
[sphere implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian_sphere.cpp) and
[coefficient/RNG base](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian_base.cpp). The sphere
source removes the director-parallel increment for 3D geometric rotation;
its planar geometric branch uses a laboratory z rotation. The projection
branch retains all deterministic torques even with planar_rotation.

The [benchmark](../benchmarks/results/brownian-sphere/README.md) compares
complete deterministic director/center trajectories and force, torque,
energy and pressure, rather than comparing nonexistent source quaternions.
Independent checks use 100-digit director recurrences with separately
computed trigonometric series and closed constant-axis solutions.
Stochastic source and native paths use different generators and draw order;
translation and planar/S2 director diffusion are compared to their laws.
The source uses laboratory Marsaglia noise; native uses laboratory Python
Random noise. Full physical and random checkpoint tails are checked exactly.
