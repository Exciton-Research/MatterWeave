# Shifted-force polar interactions

`DipoleShiftedForce` (`dipole_sf`) implements conservative charge-charge,
charge-dipole and dipole-dipole interactions whose energy, force and body
torque vanish at the cutoff. Body moments, quaternions, units and supported
geometries follow [DipoleCut](dipoles.md). The scalar model requires only
the standard library; NumPy provides array dynamics and checkpoints.

```python
from matterweave import DipoleShiftedForce, LennardJones

polar = DipoleShiftedForce(4.5, [(1,0.,0.,.3),(2,.2,.1,.1)])
repulsion = LennardJones(.2, 2.2, 4.5, cutoff_mode="quadratic_shift")
potentials = [polar, repulsion]
```

```json
[{"style":"dipole_sf", "cutoff":4.5,
  "dipoles":[[1,0,0,0.3],[2,0.2,0.1,0.1]]},
 {"style":"lennard_jones", "epsilon":0.2, "sigma":2.2,
  "cutoff":4.5, "cutoff_mode":"quadratic_shift"}]
```

Together these reproduce the electrostatic and LJ parts of LAMMPS
`lj/sf/dipole/sf`. LJ and electrostatic cutoffs may differ. There are no
long-range self, image, background or tail corrections in this truncated
model; nonneutral finite systems are allowed. Use
[DipoleEwald](dipole-ewald.md) for periodic long-range electrostatics.

## Smooth energy and analytic forces

For `t=r/rc`, multiply the three bare electrostatic energies by

```text
S_qq = (1-t)^2
S_qp = (1-t)^2 * (1+2*t)
S_pp = (1-t)^2 * (1+2*t+3*t^2)
```

The Cartesian force differentiates both the radial bare energy and its
switch. Torques differentiate the moment directions. A charge-dipole
switch cannot replace the pure-dipole switch: these are distinct
prescribed functions. Factored expressions preserve the quadratic energy
and linear force limits near the cutoff. Each pair contributes its full
noncentral stress, including the lower shear components required by the
native shear barostat. No finite differences are used during evaluation.

`include_charge_charge=False` removes only the shifted charge-charge term.
The dielectric divides all electrostatic energies, forces and torques.
Coulomb special-bond weights scale all three electrostatic terms once;
the separate LJ model uses its own LJ weights.

Optional `coefficients` rows are `(type_i,type_j,cutoff,scale)`. Explicit
rows override the default cutoff and scale one. Unspecified unlike
cutoffs mix the like cutoffs using `mix="geometric"`, `"arithmetic"` or
`"sixthpower"`; unspecified unlike scales are one. The scale can be any
finite number, including zero. Pair types must have body-moment rows.
The completed table is embedded in specifications and checkpoints, and
`model.cutoff` reports its largest search radius. Consequently smaller
implicit pair cutoffs survive restart even when another pair uses a
longer cutoff. The largest cutoff must fit within half each periodic face
spacing. Zero moments can represent charge-only species.

## Quadratic-shift Lennard-Jones

Both `LennardJones` and `LennardJonesMixture` accept
`cutoff_mode="quadratic_shift"`. For the raw pair energy `u` and radial
force `F=-u'`, the energy inside each pair's cutoff is

```text
U(r) = u(r)-u(rc) + (r^2-rc^2)*F(rc)/(2*rc)
F_quadratic(r) = F(r) - r*F(rc)/rc
```

The energy and force are zero outside. This is the LJ prescription in
`lj/sf/dipole/sf`. Its quadratic term is evaluated with factored
polynomials to retain small endpoint energies without subtracting large
nearly equal numbers. Independent 60-digit arithmetic checks the energy
and radial force, including a separation within `1e-8` relative distance
of the cutoff.

Typed coefficients, all three LJ mixing rules, special weights, neighbor
skin, scalar evaluation, optimized array kernels, threaded execution and
checkpoint settings use the existing LJ interfaces. The existing
`force_shift` mode remains the separately defined linear energy shift.

## Integration and validation

Native scalar/array dynamics, NVT, all four NPT modes and protocols use
the regular body interfaces. Restart stores all pair tables, moment
parameters and force/torque caches. Array body setup gives Python-list
angular momenta and archive-loaded arrays the same arithmetic; the
regression checks old truncated and Ewald dipoles as well as the new
model. All 63 archived pressure checkpoints retain identical continuation.

The [reproducible benchmark](../benchmarks/dipole_shifted.py) compares
mixed, charge-only, pure dipolar, dielectric-scaled, pair-scaled,
type-dependent and LJ-mixed cases with LAMMPS, followed by full-model
NVE/NVT/isotropic-NPT trajectories and exact restart.
[Recorded results](../benchmarks/results/dipole-shifted/README.md).
Tests independently check aligned pairs, Cartesian and orientation
derivatives, all nine stress components, cutoff limits, explicit pair
tables, high-precision LJ formulas, optimized scalar/mixture kernels and
every native NPT mode's restart. These checks validate implementation on
the stated configurations, rather than a material parameter fit.

The reference spherical trajectories use dipole DLM, while native bodies
use quaternion principal-axis splitting. The isotropic MTK piston also
uses different rotational-temperature conventions; the benchmark retains
the resulting small NPT cell offset. These are the same conventions
documented for [periodic dipolar validation](dipole-ewald.md).

Both `doc/src/pair_dipole.rst` and
`src/DIPOLE/pair_lj_sf_dipole_sf.cpp` were consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The shifted-force reference is Stoddard and Ford, Phys. Rev. A 8,
1504 (1973), with multipole expressions from Allen and Tildesley,
Computer Simulation of Liquids (1987), as cited in the
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst).
