# Vashishta screened pairs and angular environments

`Vashishta` / `vashishta` implements the analytic Vashishta family with
screened charge, charge-dipole, dispersion and three-body angular terms.
It reads element-triplet potential files and runs the resulting force
field natively. The source's interpolated `vashishta/table` evaluator is
not represented by this analytic model.

## Pair and three-body energy

Before its mandatory force shift, the pair energy is:

```text
U_raw(r) = H/r^eta + coulomb_constant*Zi*Zj*exp(-r/lambda1)/r
                    - D*exp(-r/lambda4)/r^4 - W/r^6
U_pair(r) = U_raw(r)-U_raw(rc)+(r-rc)*F_raw(rc), r < rc
F_pair(r) = F_raw(r)-F_raw(rc)
```

A zero screening length means no damping, matching the source's zero
inverse length convention. D is used as written, without another factor
of one half. The bundled files already use the source's D convention.
H with eta zero is constant and vanishes under the force shift.

For center i and distinct physical neighbors j and k, the angular term is:

```text
d = cos(theta_ijk)-cos(theta0_ijk)
U_ijk = B_ijk*d^2/(1+C_ijk*d^2)
        * exp(-gamma_ij/(r0_ij-r_ij)-gamma_ik/(r0_ik-r_ik))
```

Both legs must lie strictly inside their directed r0 limits. Each
unordered neighbor pair contributes once per primary center. Forces
differentiate the angular denominator and both radial screens. Complete
cell work uses the same physical radial and angular leg separations.
Zero gamma gives a constant screen inside its leg cutoff, with a sharp
boundary. Zero angular strength bypasses unused angle geometry. Active
singular pair cores or undefined angular sites fail at overlap.

The pair kernel evaluates positive convex remainders before combining
signed radial terms. It retains quadratic energy and linear force tails
at the pair cutoff, avoiding subtraction of complete core values.
Logarithmic coefficient and charge products retain finite results when an
unscaled product would underflow or overflow. Angular screens, strengths
and denominator factors also combine in logarithms before exponentiation.

## Potential records and charge units

Constructor inputs are `records`, optional `type_elements`,
`coulomb_constant=1`, `search='auto'`, `max_images=100000`,
`max_sites=1000000`, `max_terms=10000000`. Each record contains three
element names followed by fourteen numbers in source file order:

```text
center neighbor_j neighbor_k
H eta Zi Zj lambda1 D lambda4 W rc B gamma r0 C cos(theta0)
```

Every ordered triplet of active elements is required. Pair radial fields,
gamma and r0 are selected from IJJ records. B, C and the ideal cosine
come from IJK. Pair radial fields and effective charge products must be
symmetric under exchanging their two elements; gamma and r0 may remain
directed. B, C and ideal cosine must be symmetric under neighbor exchange.
Native rejects inconsistent tables that would depend on particle order.
Unused pair fields in mixed-neighbor records can be zero.

Strengths H, D, W and B, exponents, screening lengths, cutoff lengths,
gamma, C and the Coulomb constant are nonnegative. Zi and Zj are signed;
ideal cosine lies between -1 and 1. Type mappings are `(positive_type,
element)` rows. Multiple types may map to one element. None or `NULL`
excludes a type and leaves its force zero. By default, types map to the
distinct element names in first-record order.

The charges are fitted parameters from the potential records. They are
independent of State.charges and are not equilibrated by this potential.
Native uses an explicit Coulomb conversion constant and consistent caller
units. `from_file` reads coefficients as written without automatic energy
or length conversion. For the bundled source files in metal units, use:

```python
from matterweave import Vashishta

p = Vashishta.from_file('SiC.vashishta',
                       type_elements=((1, 'Si'), (2, 'C')),
                       coulomb_constant=14.399645)
```

The constant above is the pinned source's literal metal-unit value. The
native default one is appropriate to a consistent native charge convention;
it is not a conversion of a metal-unit file's fitted charges. `from_file`
supports comments and records split across lines. JSON accepts `file`,
`type_elements` and the other constructor settings, or embedded `records`.
See the [single-element example](../examples/vashishta.json) and
[mixed-element example](../examples/vashishta-mixed.json). These runnable
examples use synthetic coefficients in native units.

## Periodic images and continued dynamics

The neighbor range includes the largest pair rc and angular r0. Large
cells use nearest-image pairs; smaller cells automatically enumerate all
physical neighbor images. Every directed image leg remains distinct in
angular sums, including multiple images of the same primary atom. A
PeriodicImages wrapper explicitly selects that enumeration as well. Pair
self images add cell work and zero center force; angular image forces
reduce onto their owning primary particles.

The model does not accept molecular exclusion weights. ImageSpecialBonds
on its wrapper is rejected. Resource bounds fail explicitly: max_images
limits lattice candidates, max_sites bounds stored neighbor stars, and
max_terms bounds active angular terms. Ordinary direct geometry also
supports finite distances whose squares lie outside the floating-point
range. Image enumeration retains its existing finite squared-cutoff limit.

Point, sphere and body NVE/NVT/NPT and Langevin runs support exact native
continuation. Coefficients, mappings, conversion constant and resource
controls are embedded in checkpoints. Both JSON forms and staged runs
continue after deleting their original run and potential files. Site
forces add no intrinsic sphere or body torque.

## Validation and references

The [benchmark](../benchmarks/vashishta.py) and
[archive](../benchmarks/results/vashishta/README.md) retain 45 source
controls, 405 frames and 54 exact native continuations. Controls cover
separate pair/angular terms, single/mixed elements, directed leg screens,
primitive orthogonal/skewed cells and NVE/NVT/NPT. Five additional static
controls within that total load the source's published SiC, InP and three
SiO potential files, preserving their checksums and metal-unit conversion.

Reduced-unit maximum energy, force and pressure differences are
`1.84e-15`, `1.45e-14` and `1.29e-16`. The published-file maximum energy
and force errors are `2.73e-12` eV and `8.74e-11` eV/Angstrom; maximum
virial error is `9.77e-11` eV. Raw dimensional source results are retained.
No source correction or source modification is applied.

There are 668 independent 120/100-digit pair and angular checks. Pair
controls span zero/nonzero damping, four exponents, three Coulomb constants
and the last representable cutoff interior; maximum relative error is
`5.37e-13`. Angular sum maximum scaled error is `1.28e-16`. Extreme charge
products and distances are checked both through the scalar law and full
evaluation. Unit tests verify every Cartesian force and all nine affine
cell derivatives of separate/combined terms for both element tables,
primitive/supercell equivalence, aliases and NULL mappings, inactive
overlaps, symmetry validation and deleted-input staged continuation.
Twenty-four additional native particle/bath controls continue exactly.
Two NVE timestep series have energy-drift ratios `3.9913` to `4.0002`.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_vashishta.rst),
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_vashishta.cpp),
[OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_vashishta_omp.cpp),
[KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_vashishta_kokkos.cpp), and
[source unit constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/update.cpp).
