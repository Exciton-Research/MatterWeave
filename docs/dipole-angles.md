# Molecular dipole orientation restraints

`DipoleAngles` / `dipole_angles` restrains a body dipole against a molecular
reference direction:

```text
U = K*(cos(gamma)-cos(gamma0))^2
cos(gamma) = unit(mu_dipole) . unit(x_reference-x_dipole)
```

Angle rows are `(dipole,reference,dummy,type)`. This follows the source
`angle_style dipole` order: the first atom carries the restrained dipole,
the second defines the reference vector, and the third is a distinct,
validated dummy. Its position contributes no energy, force or torque.
Endpoint order is preserved. Reversed rows can coexist because they
restrain different dipoles.

Coefficients are `(type,K,gamma0)`, with native `gamma0` in radians and no
extra half factor. Signed finite strengths and reference angles are
accepted. `dipoles` rows are `(particle_type,mux,muy,muz)` in body axes,
with a row for every particle type. The dipole magnitude does not change
the restraint. Active restrained dipoles must be nonzero and carried by
finite bodies; equal semiaxes represent spheres. Zero dipoles on reference
and dummy types are allowed.

The minimum-image reference vector determines analytic equal-and-opposite
center forces and a torque on the restrained body. Their orbital and spin
torques cancel, conserving total angular momentum. Full nonsymmetric cell
work includes the upper virial and separate lower shear components.
Zero-strength restraints are inactive. Active overlapping reference
centers and zero restrained dipoles fail explicitly.

## Inputs and continuation

The [runnable example](../examples/dipole-angles.json) imports molecular
topology and source `dipole` coefficients, supplies body shapes and
orientations, and declares dipoles explicitly. Source coefficients
`type K gamma0` convert degrees to radians. General hybrid sphere/dipole
data-file import is not added; ordinary molecular data can supply topology
while native JSON supplies body state and dipole moments.

Both JSON forms accept explicit or imported coefficients and preserve
ordered roles. Checkpoints embed all parameters and topology, so protocols
continue after source files are removed. Native sphere and triaxial body
dynamics support NVE, NVT, NPT and Langevin with exact continuation.
Other dipolar pair potentials can be composed explicitly.

## Validation and source differences

The [benchmark](../benchmarks/dipole_angles.py) and
[archived controls](../benchmarks/results/dipole-angles/README.md) retain
45 source controls, 331 frames and 29 exact native continuations. Six
profiles cover zero/pi/ordinary targets, signed strengths, reversed roles
and two simultaneous restraints. Independent vector-energy, force, torque
and full virial checks cover 30 configurations. Tests also verify every
Cartesian, rotational and affine derivative, global rotations, angular
momentum, winding, dummy independence and deleted-input protocols.

Native body rotation and source `update dipole/dlm` use different second
order rotational integrators. Three fixed-duration controls halve the
timestep and reduce moment/force/torque differences by approximately four.
Native NVE energy drift also converges at second order for spheres and
triaxial bodies. Same-state source force, torque and energy agreement is
within `1.2e-15` in these controls.

Two source behaviors are retained as explicit audits:

* Source reports zero angle virial, although the force couple has nonzero
  shear work. Its isotropic trace is zero. Native retains the full force
  moment tensor. Benchmark pressure comparisons add the independently
  reconstructed missing virial to raw source pressure; corrections and raw
  output are archived.
* At exactly parallel or antiparallel dipole/reference directions the
  serial source skips the energy tally along with its zero force couple.
  Native retains the analytic energy and zero torque. Separate unchanged
  source decks give zero versus native energies `.03679472806` and
  `1.15152546302`. The source KOKKOS implementation has a similar early
  return; the OpenMP implementation divides by the zero couple norm.
  These suffix observations are source inspections; the archived runs use
  the serial reference.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_dipole.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/DIPOLE/angle_dipole.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
Parent source code is unchanged.
