# Integrated colloid pair interactions

`Colloid` / `colloid` evaluates the exact integrated Lennard-Jones energies
for sphere/sphere, sphere/point-solvent and point/point pairs. It supplies
analytic Cartesian forces and cell work, supports molecular exclusions and
primitive-cell image sums, and runs with point or finite-body state. It uses
the standard library and has no LAMMPS runtime dependency.

Every coefficient row is `(type1,type2,A,sigma,diameter1,diameter2,cutoff)`.
All type pairs are supplied explicitly. A is a finite Hamaker amplitude,
including zero or negative values; sigma is positive. Each type has a
consistent nonnegative interaction diameter. Zero diameter selects a point
solvent site. The cutoff must exceed the sum of the interaction radii.
No parameter mixing is inferred.

```json
"potentials":[
  {"style":"colloid", "cutoff_mode":"energy_shift", "coefficients":[
    [1,1,2,0.35,0,0,3],
    [1,2,0.7,0.3,0,1.2,3.5],
    [2,2,0.4,0.3,1.2,1.2,4]
  ]}
]
```

Interaction diameters are model parameters and do not read or change
`State.radii`. As in the source, those radii control mechanical inertia
independently. The model applies no torque. Supplying finite radii still
allows the existing rotational integrators and thermostats to evolve spin.
`search` accepts `auto`, `all` and `cell`; no new optimized kernel is implied.

For two point sites the energy is `A/36*((sigma/r)^12-(sigma/r)^6)`.
Thus A=144*epsilon reproduces ordinary Lennard-Jones epsilon. One finite
radius integrates that kernel over a uniform ball; two finite radii give
the full two-sphere volume integral, with the source Hamaker convention.
These are the equations in the [LAMMPS colloid manual](https://docs.lammps.org/pair_colloid.html).
The independent benchmark integrates spheres with number density
`6/(pi*sigma^3)`, which retains the same A across these limiting forms.
Compose [surface screening](surface-screening.md) to add the DLVO electrolyte
term using actual mechanical sphere radii.

`cutoff_mode` is `none` by default. `energy_shift` subtracts the pair energy
at its own cutoff. `force_shift` also subtracts the cutoff radial force and
adds the corresponding linear energy term. The first two match source
`pair_modify shift no/yes`; force shift is an additional conservative native
option. `special_bonds` uses the existing LJ weights. `PeriodicImages`
enumerates all finite-cutoff neighbors and self-image cell work, including
image-resolved molecular exclusions.

For data import, choose `"lammps_coefficients":"colloid"` with a complete
`PairIJ Coeffs` table; a single-type diagonal table also works. Supply
`cutoff` in the model when the file omits per-pair cutoffs. Explicit and
imported coefficients cannot be combined. The importer does not reproduce
source mixing rules. Unlike the source, native validation requires each
type's diameter to agree across every supplied pair row.

Nonzero interactions reject contact or overlap, where the volume integral
diverges. Zero-amplitude or excluded pairs contribute zero. The sphere
integral cancels several leading terms at large separation; native energy
and analytic derivatives retain enough internal precision for its physical
remainder. Tests include the asymptotic attraction
`-16*A*a^3*b^3/(9*r^6)` and its radial derivative at r=1e6.

## Validation and references

[Archived benchmark](../benchmarks/results/colloid/README.md) compares 32
controls, 352 frames and 42 exact NVE/NVT/NPT continuations. All three pair
branches, equal/unequal sizes, negative A, both source cutoff modes,
orthogonal/triclinic/partial cells and primitive self images are covered.
Maximum source trajectory force/energy differences are 2.09e-16/3.65e-17.
At identical coordinates, source force differences are below 5.56e-17.

Independent 64/96-node radial/angular Gauss integrals check the one- and
two-sphere energies; their maximum energy/convergence differences are
2.36e-16/1.51e-16. Differentiating those independent integral values gives
force differences below 2.63e-14. Five energy refinements give drift ratios
between 3.9895 and 4.0012 when halving dt. Tests also cover Cartesian/affine
derivatives, smooth force cutoffs, fixed interaction diameters, molecular
weights, arbitrary primitive images, PairIJ import, malformed input and
point/sphere protocol restart after deleting the JSON source.

References: [LAMMPS colloid manual](https://docs.lammps.org/pair_colloid.html)
and `src/COLLOID/pair_colloid.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
