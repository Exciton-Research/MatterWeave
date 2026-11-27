# Analytic planar confinement

`PlanarWall` (`planar_wall`) provides fixed Cartesian wall potentials for
point particles, molecular/material force fields and finite bodies. One
object describes one face; add multiple objects for a channel or box.
Methods are `lj93`, `lj126`, `lj1043`, `harmonic`, `morse` and `colloid`.
Each includes analytic radial forces, selectable cutoff shifts, wall
reaction and explicit stress/work conventions.

```python
from matterweave import PlanarWall, Cell

cell = Cell((10.,10.,6.), periodic=(True,True,False))
walls = [PlanarWall(face="zlo", position=0., method="lj93", epsilon=.3, sigma=.8),
         PlanarWall(face="zhi", position=6., method="lj93", epsilon=.3, sigma=.8)]
```

```json
{"style":"planar_wall", "face":"zlo", "position":0.0,
 "method":"lj93", "epsilon":0.3, "sigma":0.8, "cutoff":2.5}
```

Use root `"box":[10,10,6]` and `"periodic":[true,true,false]` for that
run-file cell. `particles` optionally selects scalar particle IDs or
array/run-file row indices. Other particles receive no wall interaction.
All coefficients and selections are embedded into checkpoints.

Faces are xlo, xhi, ylo, yhi, zlo, zhi. A low face interacts on its
higher-coordinate side; a high face on its lower-coordinate side.
Position is a fixed Cartesian coordinate. `PlanarWall.at_edge(cell,face,
**options)` captures a current zero-origin box edge as a numeric position;
it does not move with later cell changes, matching the reference EDGE
capture. Positions and force-field parameters use the run's chosen units;
there is no automatic conversion or force-field assignment.

The wall normal must be nonperiodic unless `allow_periodic=True` is set
explicitly. Periodic coordinates are evaluated in the primary cell image,
so translating a particle by a periodic lattice vector preserves its wall
energy/force. Position-based work uses that same primary image. This
agrees with the reference's wrapped-coordinate wall evaluation on valid
configurations. Walls do not create boundary reflections or remove atoms.
Particles on/behind a wall are rejected, including for LJ 10-4-3; the
reference's LJ 10-4-3 routine instead skips those particles. Finite Morse
or harmonic barriers therefore still require a resolved timestep.

## Potentials and cutoff conventions

Let r be the positive center-to-wall distance, epsilon the strength,
sigma the LJ length and rc the cutoff. Bare energies are

```text
lj93:     epsilon * [2/15*(sigma/r)^9 - (sigma/r)^3]
lj126:    4*epsilon * [(sigma/r)^12 - (sigma/r)^6]
lj1043:   2*pi*epsilon * [2/5*(sigma/r)^10 - (sigma/r)^4
             - sqrt(2)*sigma^3/(3*(r+0.61*sigma/sqrt(2))^3)]
harmonic: epsilon*(r-rc)^2
morse:    epsilon*[exp(-2*alpha*(r-length))-2*exp(-alpha*(r-length))]
```

Epsilon is nonnegative, with energy units except harmonic, where it is
energy/distance^2. Sigma is positive for LJ/colloid and ignored for
harmonic/Morse. Morse uses positive `alpha` in inverse distance and
nonnegative `length` as its equilibrium distance. Cutoff is positive.
A zero strength is allowed. Native errors identify nonfinite results
rather than propagating an invalid force.

`cutoff_mode` is `energy_shift` by default, matching the reference wall
energies: `U(r)-U(rc)` below rc and zero above. Force is the negative
radial derivative, directed along the inward wall normal; attractive
tails therefore have a negative inward force. `none` retains bare
energy and can introduce an energy jump at rc. `force_shift` evaluates
`U(r)-U(rc)-(r-rc)*U'(rc)`, making force continuous as well. Harmonic
already has zero energy and force at rc, so these choices coincide.

Power-difference factors and expm1 forms preserve small shifted energies
near the cutoff. Force-shifted inverse powers use their quadratic series
limit. Morse differences avoid multiplying an underflowed cutoff
exponential by an overflowing distance exponential. These choices retain
analytic forces without numerical differentiation.

## Integrated colloid wall

`method="colloid"` integrates an LJ sphere against a material half-space.
It requires a positive `State.radii` value for each selected particle.
The cutoff is a **center** distance; a sphere touching or penetrating the
wall is rejected. Different radii use different cutoff energy shifts.
Ellipsoid geometry is not substituted for a spherical colloid radius.

For radius R and surface gap D=r-R, the bare energy is

```text
epsilon * {sigma^6/7560 * [(6*R-D)/D^7 + (D+8*R)/(D+2*R)^7]
           - [2*R*r/(r^2-R^2) + log(D/(D+2*R))]/6}
```

The repulsive term is evaluated as a factored polynomial in R/r; the
attractive far-field series avoids cancellation when R/r is small.
Analytic derivatives use the same limits. Rare near-cutoff colloid
evaluations use standard-library Decimal arithmetic to retain the
small shifted energy, including force shifts. No optional special-function
library or external runtime is needed.

## Wall force and pressure work

`energy_force(distance, radius=None)` returns one particle's energy and
inward-normal force. `reaction_force(state)` returns the total Cartesian
force on the wall, opposite the sum of its particle forces.

`virial_mode="wall"` is the reference default: its diagonal contribution
is center-to-wall distance times inward-normal force. It measures wall
traction. `virial_mode="position"` instead uses the primary-image
Cartesian position outer particle force, including all nine components
through `Evaluation.virial_lower`. It is the coordinate-work tensor for
a wall held fixed while particle coordinates deform in that image.
`virial_mode="none"` excludes the external contribution.

Point-particle triclinic/stress integration now consumes the supplied
lower cell-work components, as finite-body integration already did.
For `h_dot=G*h`, an upper-triangular `G_ab` couples to `W_ba`.
Earlier point integration discarded those components, which could
produce shear under an external force doing no work in that direction.
The repair applies to position-based fields/walls and Gaussian-overlap
charge responses. Current checkpoints continue exactly; older trajectories
affected by that error continue with the corrected work law. Ordinary
symmetric-force pressure continuations remain unchanged.

A fixed high wall away from the origin can have different wall-traction
and coordinate-work moments. Choose the convention appropriate to the
measurement and cell deformation. For a channel with z walls and xy
pressure control, the wall normal is inactive; wall energy is independent
of the transverse dilation. The benchmark checks this combined setup.
Walls exert no body torque because these forces act through centers.

The standard library supports scalar forces, minimization and dynamics.
NumPy adds NVT, pressure control, protocols and exact continuation through
ordinary engine interfaces. Native bulk
interactions compose with any number of walls. The benchmark includes
256-particle confined-fluid NVE and coupled xy NPT with bulk LJ forces,
two wall faces and a nonperiodic normal direction. Colloid sphere dynamics
also preserve rotation state and checkpoint continuation.

User-supplied [tabulated walls](tabulated-walls.md) use the same geometry,
selection and work conventions. [Expression and outside-only walls](expression-walls.md)
add user formulas and exterior harmonic restraints. [Fixed region walls](region-walls.md)
add sphere/cylinder/block/arbitrary-plane geometry. Moving/variable walls and
reflective/stochastic boundaries are not included in
this class. Fixed walls and their captured edge coordinates remain fixed
through protocol stage changes unless the model itself is replaced.

## Validation and references

Independent 100-digit energy formulas and high-precision derivatives
check all six laws and all three cutoff conventions, down to relative
cutoff gaps of `1e-15` and colloid radii of `1e-15`. Tests check every
Cartesian and nine coordinate-work derivative, six faces, selections,
reaction forces, periodic-image invariance, domain errors, minimization,
scalar/array agreement, sphere/pressure restart and staged protocols.
[Reference measurements and reproduction](../benchmarks/results/planar-walls/README.md).

Both `doc/src/fix_wall.rst` and
`src/fix_wall{,_lj93,_lj126,_lj1043,_harmonic,_morse}.cpp`, plus
`src/COLLOID/fix_wall_colloid.cpp`, were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The analytic equations and material conventions follow the
[reference wall manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_wall.rst).
