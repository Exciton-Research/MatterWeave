# Surface-screened colloids and DLVO composition

`YukawaColloid` / `yukawa_colloid` evaluates
`U=A/kappa*exp(-kappa*(r-ri-rj))` and its analytic radial force
`A*exp(-kappa*(r-ri-rj))`. It requires finite spherical `State.radii`,
including when used through JSON. This surface-separation law uses A in
energy/distance units and differs from the existing point-charge Yukawa
law containing `1/r`.

Coefficient rows are `(type1,type2,A,cutoff)`. All used type pairs require
explicit coefficients. A can have either sign; kappa and cutoff are finite
and positive. No mixing, surface charge or potential is inferred. Each
pair reads the actual particle radii, so native evaluation supports
per-particle sizes within the same type. The pinned source requires radii
to agree within each type; matched source controls obey that restriction.

```json
"radii":[0.4,0.6,0.4],
"potentials":[
  {"style":"yukawa_colloid", "kappa":1.3, "cutoff_mode":"energy_shift",
   "coefficients":[[1,1,0.3,3],[1,2,0.7,3.5],[2,2,0.4,4]]}
]
```

Adding an [integrated colloid](colloid.md) term gives the DLVO composition
of volume attraction/repulsion and electrolyte screening. Supply its
interaction diameters separately: that model reads fixed pair diameters,
while surface screening reads mechanical radii. They can be chosen to
represent the same physical particles. The surface law is the source's
Derjagin approximation for surface gaps small compared with the combined
particle radii. Its algebra also remains defined at negative surface gaps
until an exponential exceeds the finite numerical range; coincident
centers have no unique force direction and are rejected.

The default `cutoff_mode` is `none`; `energy_shift` subtracts the energy
at each pair's cutoff, matching source `pair_modify shift yes`.
`force_shift` additionally subtracts the cutoff radial force and adds the
matching linear energy term. Native shifted expressions avoid cancellation
for small kappa and near the cutoff. As kappa approaches zero, the energy
shift limit is `A*(cutoff-r)` with radial force A; force-shift energy/force
approach `A*kappa*(cutoff-r)^2/2` and `A*kappa*(cutoff-r)`. Kappa zero
itself is rejected because the original unshifted energy is undefined.

`special_bonds` uses LJ molecular weights, and `PeriodicImages` includes
all finite-cutoff neighbors, self-image work and optional translated
exclusions. The force is central and produces no spin torque. Existing
sphere NVE/NVT/NPT, rotational Langevin, minimization and restart paths
apply. Python evaluation uses the standard library.

Data files with `Pair Coeffs`/`PairIJ Coeffs` can import A and optional
cutoff through `"lammps_coefficients":"yukawa/colloid"`. Supply kappa
explicitly in the native model and supply `cutoff` when omitted in the
file. Sphere data provides mechanical sizes and masses. Full hybrid
force-field assignment is not inferred from coefficient comments.

## Validation and references

[Archived benchmark](../benchmarks/results/yukawa-colloid/README.md)
compares 26 source controls, 286 frames and 36 exact continuations. Three
screening strengths, composed DLVO interactions, both source cutoff modes,
orthogonal/triclinic/partial cells and primitive self images are present.
Source uses `nve/sphere`. Maximum trajectory force/energy differences are
1.39e-15/1.34e-15; identical-coordinate force differences are below
2.23e-16, and pressure below 2.09e-17 including image work.

Five energy refinements, including native polydisperse force-shifted
spheres, have timestep-halving drift ratios between 3.99978 and 4.00003.
Independent pair formulas and small-kappa limits through 1e-300 agree
within 1.57e-12 relative error. Native torque-free spin stays exactly
constant; continuation compares angular velocities as well as forces,
positions, pressure and extended energy. Tests also cover Cartesian/affine
derivatives, coefficient import, per-particle sizes, molecular weights,
cutoff smoothness, invalid input and restart after deleting input files.

References: [LAMMPS yukawa/colloid manual](https://docs.lammps.org/pair_yukawa_colloid.html)
and `src/COLLOID/pair_yukawa_colloid.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
