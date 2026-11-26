# Native ellipsoids and Gay-Berne fluids

Regular ellipsoids now have native translation, orientation, angular
momentum, torques, NVE and Nose-Hoover NVT dynamics. `GayBerne` implements
anisotropic pair energy with analytic Cartesian forces and torques,
including mixtures of ellipsoids and spheres represented as ellipsoids.
Execution uses the native engine; LAMMPS is used only for validation.

## Import and run a system

The [27-particle example](../examples/ellipsoid-fluid.json) reads positions,
orientations, shapes, angular momenta and Gay-Berne coefficients from its
[LAMMPS data file](../examples/ellipsoid-fluid.data), then thermostats all
translation and rotation degrees of freedom:

```sh
matterweave --input examples/ellipsoid-fluid.json --body-temperature \
  --temperature --pressure --extended-energy --dump ellipsoids.dump \
  --checkpoint ellipsoids.npz > ellipsoids.csv
matterweave --resume ellipsoids.npz --steps 100 --body-temperature \
  --pressure --extended-energy > continued.csv
```

`atom_style ellipsoid` import supports finite-size particles with
`ellipsoidflag=1`. Ellipsoids rows specify **diameters**, converted to
native semiaxes; density and volume determine per-particle mass.
Velocities rows contain space angular momentum, not angular velocity.
Pair Coeffs and PairIJ Coeffs are imported by explicitly selecting
`"lammps_coefficients":"gayberne"`. Set `gamma`, `nu`, `mu`, `mix`
and a global `cutoff` if the coefficient rows omit it. These global
settings cannot be inferred from a data file.

All values keep their input units. No conversion from LAMMPS real or
metal units, or assignment of a force field from coordinates, is automatic.
Conflicting relative well depths for one type are rejected; the importer
does not silently keep whichever conflicting row appeared last.

## State and integration

```python
from matterweave import Cell, GayBerne, State, velocity_verlet

state = State([0, 1], [1., 2.], [[1., 1., 1.], [3.8, 1.6, 1.4]],
              [[.1, 0., 0.], [-.1, .03, .02]], Cell([16.]*3), types=[1, 2],
              semiaxes=[(.5, .8, 1.1), (.7, .6, .9)],
              quaternions=[(.9, .2, .3, .1), (.8, -.1, .2, .3)],
              angular_momenta=[(.1, .2, .3), (-.1, .3, .1)])
pair = GayBerne([(1, 1, .4, 1., 6.), (2, 2, .5, 1.2, 6.)],
               [(1, .8, 1.2, .5), (2, 1.1, .7, 1.3)])
frames = velocity_verlet(state, [pair], .002, 100)
```

`semiaxes` are positive body-frame `(a,b,c)` values. Quaternions have
`(w,x,y,z)` order and rotate body coordinates into the laboratory frame.
Input orientations are normalized to floating-point precision; zero
quaternions are rejected. Default orientation is the identity and default
angular momentum is zero. Ellipsoid fields and the existing sphere
`radii`/`angular_velocities` representation are mutually exclusive.

Principal moments are `m*(b^2+c^2)/5`, `m*(a^2+c^2)/5`, and
`m*(a^2+b^2)/5`. The scalar state exposes
`principal_moments_of_inertia` and `spin_angular_velocities`.
Rotational energy is `sum_a L_body,a^2/(2*I_a)`. Total kinetic energy
includes translation and rotation.

Torque half-kicks update space angular momentum. Quaternion drift uses
the symmetric principal-axis Hamiltonian splitting (no-squish/DLM):
z/2, y/2, x, y/2, z/2. Each subflow is an exact body-axis rotation;
space angular momentum stays fixed during torque-free drift. This
differs from LAMMPS `nve/asphere`'s Richardson quaternion update. The
native method reverses to floating-point precision and has second-order
energy convergence; finite-timestep trajectories approach the reference
as the timestep decreases.

NumPy `periodic_md` accepts the same three shape/orientation fields and
returns read-only snapshots. `NoseHoover` settings in `nvt` thermostat
both velocity and angular momentum, using all `6*N` degrees of freedom.
Chains, substeps and absolute-step temperature ramps are supported.
Constant-target NVT reports extended energy including the thermostat;
ramps return `None`.

`kinetic_temperature` and CLI `--temperature` retain their translational
convention. Use `kinetic_temperature(frame, include_rotation=True)` or
CLI `--body-temperature` to include spin. No center-of-mass degrees of
freedom are removed automatically. Mechanical pressure uses translational
center kinetic moments and the center pair virial, excluding spin.

Dumps include shape **diameters**, quaternion components and angular
momentum. Checkpoint version 21 stores shape, orientation, momentum,
actual forces, torques, virial, energy and any thermostat chain state.
Continuation is exact, including during NVT ramps and protocol changes.
Older point-particle, sphere and pressure-control archives remain readable.

## Gay-Berne conventions

The `gayberne` style has pair rows `(i,j,epsilon,sigma,cutoff)` and
per-type `well_depths` rows `(type,epsilon_a,epsilon_b,epsilon_c)`.
Unspecified cross pairs use the selected geometric, arithmetic or
sixth-power mixing rule. Like-pair rows and positive relative well
depths are required for every type. Shapes must agree within each type.

With body-to-space rotation `R`, form
`G_i=R*diag(a^2,b^2,c^2)*R.T` and
`B_i=R*diag(epsilon_a^(-1/mu),epsilon_b^(-1/mu),epsilon_c^(-1/mu))*R.T`.
For direction `n`, center separation `r`, and pair sigma:

```text
G = G_i + G_j; B = B_i + B_j
contact = sqrt(2/(n.T*inverse(G)*n))
h = r - contact
rho = sigma/(h + gamma*sigma)
s_i = (a_i*b_i+c_i^2)*sqrt(a_i*b_i)
eta = (2*s_i*s_j/det(G))^(nu/2)
chi = (2*n.T*inverse(B)*n)^mu
U = 4*epsilon*(rho^12-rho^6)*eta*chi
```

The implementation differentiates these expressions analytically for
forces and both space torques. Gamma and mu must be positive, nu
nonnegative, and the shifted surface separation positive. A center
overlap or invalid matrix geometry fails explicitly.

When both particles have spherical shape and isotropic relative wells,
the style uses ordinary 12-6 LJ, following LAMMPS, even if sigma differs
from the shape diameter. `cutoff_mode="energy_shift"` shifts only these
LJ sphere pairs; anisotropic pairs retain the unshifted center cutoff,
also following LAMMPS. Special pair weights scale energy, forces and both
torques once. Global orbital-plus-spin angular momentum is conserved.

The six virial components follow `W_ab=sum r_a*F_b`. They need not form
a symmetric center virial for noncentral ellipsoid forces. The benchmark
uses a translational temperature compute for LAMMPS pressure; its
`temp/asphere` vector additionally contains body-frame spin moments.

## Validation and scope

[Benchmark and reproduction](../benchmarks/results/ellipsoids/README.md)
cover triaxial mixtures, the spherical limit, alternate mixing, NVE,
NVT chains/ramps, source import and exact restart. Independent checks
cover aligned side/end energies, an exact principal-axis rotor, all
Cartesian/orientation energy derivatives, virials, rotation covariance,
angular momentum, time reversal and energy convergence.

The reference LAMMPS mixed ellipsoid/LJ-sphere torque with mu=2 omits
the `mu*chi^((mu-1)/mu)` derivative factor in `gayberne_lj`. A separate
reproducer differentiates the reference's own energy: native torque
agrees within 6e-13, while reference torque differs by 4.23e-4. The
native model follows the energy derivative. Matched trajectory controls
use fully anisotropic particles at mu=2, or mixed shapes at mu=1.
The CPU OpenMP implementation calls the same analytic pair helper.

Current support is fixed-cell NVE and Nose-Hoover NVT. Ellipsoid NPT,
Langevin rotation, constraints, orientation minimization, mixed point/
ellipsoid data, lines, triangles, general bodies and superellipsoids
remain extensions. Gay-Berne force evaluation requires the arrays extra;
the free rigid-rotor scalar integrator does not require NumPy.

References consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`:

- [Gay-Berne manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_gayberne.rst), `src/ASPHERE/pair_gayberne.cpp`.
- [NVE/asphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve_asphere.rst), `src/ASPHERE/fix_nve_asphere.cpp`, `src/math_extra.cpp`.
- [NVT/asphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nvt_asphere.rst), `src/ASPHERE/fix_nh_asphere.cpp`, `src/ASPHERE/compute_temp_asphere.cpp`.
- [Data-file conventions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/read_data.rst), `src/atom_vec_ellipsoid.cpp`.
