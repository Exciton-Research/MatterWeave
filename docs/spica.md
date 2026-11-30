# SPICA pairs and bending

`SPICAPairs` / `spica_pairs` implements the four normalized Mie forms
`lj9_6`, `lj12_4`, `lj12_5` and `lj12_6`. Each coefficient row is
`(type_i,type_j,kind,epsilon,sigma,cutoff)`. Supply every interacting type
pair explicitly. There is no implicit mixing. The default cutoff retains
the raw energy; `energy_shift` and the native `force_shift` are also
available. Molecular weights and explicit periodic images use the same
pair machinery as the other radial laws.

`SPICAAngles` / `spica_angles` combines harmonic bending with a repulsive
endpoint core:

```text
U = K*(theta-theta0)^2 + scale*R(r13)
R(r) = Mie(r)+epsilon, r < sigma*(n/m)^(1/(n-m))
       0, otherwise
```

Angles are `(i,j,k,type)`; coefficients are `(type,K,theta0[,scale])`.
Native angles use radians, and the scale defaults to one. Endpoint pair
rows are `(type_i,type_k,kind,epsilon,sigma)`. These parameters are supplied
explicitly, separately from any nonbonded pair potential. A zero scale may
omit the endpoint table. A zero well depth disables its repulsion.

The endpoint distance follows the two minimum-image molecular arms through
the central atom. It is not folded again into a separate endpoint minimum
image. Analytic forces include the full radial and angular cell work. The
repulsive minimum uses stable exponential remainders, preserving quadratic
energy and linear force arbitrarily close to the computed minimum.
Zero-length arms, active overlapping cores and nonstationary collinear
angular cusps fail explicitly.

## Inputs and continuation

The [pair example](../examples/spica-pairs.json) supplies a mixed pair table.
The [molecular example](../examples/spica-angles.json) imports topology and
source angle coefficients and composes the angle with excluded nonbonded
pairs. Its `special_bonds` settings apply to the pair term. The explicit
angle core remains part of the angle interaction.

Source `spica` and `sdk` angle rows accept `K theta0`, `K theta0 scale`, or
the legacy `K theta0 kind epsilon sigma`. Only `theta0` is converted from
degrees. In the legacy form, positive epsilon enables the core and zero
disables it, as in the source; endpoint parameters still come from the
explicit native pair table. Source SPICA pair coefficients are provided by
`pair_coeff` commands rather than data-file PairCoeffs; native JSON supplies
those rows explicitly. General source script execution is not supported.

Charged SPICA systems compose this pair law with a separate native Ewald or
PPPM charge potential. Checkpoints embed all angle/pair parameters and
imported topology. Both JSON forms support continuation after the original
files are removed. Point, sphere and body particles support NVE, NVT, NPT
and Langevin dynamics with exact restart.

## Validation and conventions

The [benchmark](../benchmarks/spica.py) and
[archived results](../benchmarks/results/spica/README.md) retain 124 matched
source controls, 628 frames and 66 exact continuations. They cover every
pair/core form, mixed species, angle scales zero/one, cutoff edges,
primitive-cell images, winding, the SDK alias and three charged ensembles.
Sixteen independent 100-digit core checks have relative error below
`6.7e-16`. Tests also check Cartesian forces, all nine affine derivatives,
fractional scales, source imports and deleted-input protocols.

Separate unchanged source decks document two implementation conventions:

* Source stores per-type repulsive scales but does not apply them in its
  compute loop. A positive scale on any type enables full cores globally.
  Native scales multiply each type's core energy and force as specified.
  Fractional and mixed zero/one source controls reproduce the difference.
* A small wound molecule can have additional nonbonded endpoint images
  inside a sufficiently long pair cutoff. The isolated angle control uses
  a shorter pair cutoff. A separate long-cutoff control independently
  reconstructs the additional pair energy and force.

Charged comparisons disable the source Coulomb lookup table and converge
the reciprocal cutoff at 12. Source Ewald uses a reciprocal sphere; native
Ewald retains its established cube. An independent reciprocal-mode audit
reconstructs the difference at cutoff 5. Source also uses a polynomial
real-space erfc approximation. Charged errors compare against its raw
output after subtracting the independently calculated erfc energy, force
and virial differences; raw output and per-frame corrections are retained.
No parent LAMMPS source is changed.

Both manuals and implementations were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_spica.rst),
[angle manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_spica.rst),
[pair source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/CG-SPICA/pair_lj_spica.cpp),
[charged pair source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/CG-SPICA/pair_lj_spica_coul_long.cpp),
and [angle source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/CG-SPICA/angle_spica.cpp).
