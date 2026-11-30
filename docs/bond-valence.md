# Scalar and vector bond-valence corrections

`BondValence` / `bond_valence` and `BondValenceVector` /
`bond_valence_vector` add the site penalties used by source `bondval` and
`bondval/vec`. These are contributions to a larger force field. Supply
the appropriate charge, short-range repulsion and angle terms separately
for a fitted material model. Native compositions can use the existing
inverse-power and electrostatic models directly.

## Site energies and complete forces

Inside each type pair's cutoff, the bond valence is `v_ij=(r0_ij/r)^alpha_ij`.
Let `n_ij=(position_i-position_j)/r`. The energies are:

```text
V_i = sum_j v_ij
W_i = sum_j v_ij*n_ij
U_scalar = sum_i S_i*(V_i-V0_i)^2
U_vector = sum_i D_i*(dot(W_i,W_i)-W0_i^2)^2
```

The direction convention matches the source implementation. Reversing all
vectors also leaves the vector energy unchanged. Scalar forces include
the site-energy derivatives at both ends of every pair. Vector forces
also include the derivative of the direction, so they generally have a
component perpendicular to the bond. The complete virial uses those same
physical pair displacements and forces. `valences(state)` returns scalar
or vector descriptors in particle order; `atomic_energies(state)` returns
the individual site energies.

Every cutoff is sharp and unshifted. An isolated site retains its baseline
penalty `S*V0^2` or `D*W0^4`; zero interactions do not remove that energy.
The scalar source explicitly disables pairs with alpha zero. The vector
source instead gives them unit directional valence, including r0 zero.
Native preserves this distinction. For positive alpha, r0 zero disables
the pair. Active overlapping sites fail explicitly; inactive pairs bypass
unused geometry. Finite-range sums use compensated summation, and powers
use logarithms of distance ratios. Results outside the finite numeric
range fail explicitly.

## Parameters, images and imports

Both constructors accept `coefficients`, `cutoff=3`, `power=2`,
`images=False`, `search='auto'`, `max_images=100000`. Each coefficient row is:

```text
(type_i, type_j, r0, alpha, penalty, target [, cutoff])
```

Rows must explicitly cover every pair of declared types; there is no
coefficient mixing. Types are positive integers. r0, alpha and target are
nonnegative, penalty is signed, and cutoffs are positive. Only diagonal
rows supply the penalty and target for each site type. Off-diagonal
penalty/target values are retained in the input representation and ignored
by the energy, following the source. An omitted pair cutoff uses the
constructor's cutoff. There is no implicit conversion of energy or length.

The default uses nearest images. `images=True` or a `PeriodicImages`
wrapper sums every finite-range image, including self pairs, orthogonal,
skewed and partly periodic cells. Scalar self images add twice to the
primary site's valence and retain their cell work. Opposite vector self
images cancel, yielding the isolated vector baseline and zero cell work
in a primitive Bravais cell. The corrections do not accept molecular
exclusion weights; ImageSpecialBonds on their wrapper is rejected.

`read_lammps_data(...).pair_coefficients('bondval', cutoff)` and the
`bondval/vec` equivalent read Pair Coeffs or PairIJ Coeffs with four
parameters and an optional cutoff. A global cutoff is required when a row
omits it. Multiple types normally require a full PairIJ section because
the native models require explicit unlike pairs. JSON supports
`lammps_coefficients: 'bondval'` or `'bondval/vec'` on the corresponding
style when importing a system. Both JSON forms embed the resolved rows.
See the [scalar](../examples/bond-valence.json) and
[vector](../examples/bond-valence-vector.json) examples.

Point, sphere and body NVE/NVT/NPT and Langevin runs support exact native
continuation. Imported coefficients, cutoff controls and image settings
survive deletion of the original run and data files. Individual particle
sites receive no intrinsic rotational torque.

## Source force-power convention

The inspected source always reports the quadratic energies above, but
multiplies their forces by `power/2`. Its power setting does not change
the energy exponent. Thus power two is required for forces to differentiate
the reported energy. Native requires power two and rejects other settings.
This same force multiplier appears in the OPENMP and KOKKOS variants.

Eight separate source audits use powers 0, 1, 3 and 4 in both styles.
Source energies remain unchanged; force and virial predictions with the
power/2 multiplier agree within `9.77e-14` in force. Raw force differences
from the conservative quadratic models range from `1.004` to `3.991`.
The archive preserves the raw source results and predicted differences.
No source code is changed or source force correction applied to matched
controls, which all use power two.

## Validation and references

The [benchmark](../benchmarks/bond_valence.py) and
[archive](../benchmarks/results/bond-valence/README.md) retain 64 matched
controls and 424 source frames, plus the eight power audits. Controls
include heterogeneous pairs, individual cutoffs, imported coefficients,
zero/noninteger exponents, dimers inside/outside the cutoff, primitive
orthogonal/skewed images and NVE/NVT/NPT. Maximum energy, force and
pressure differences are `5.45e-15`, `5.25e-14` and `7.29e-17`.

There are 362 independent 110/100-digit dimer and heterogeneous-site
controls, with maximum scaled error `1.56e-15`. Tests check every Cartesian
force, all nine cell derivatives, noncentral forces for exponent zero,
site baselines, particle permutation, image cancellation, source import,
both JSON forms and deleted-input staged continuation. Twenty-four
additional native particle/bath controls contribute to 54 exact native
continuations. NVE timestep refinement gives drift ratios `4.00000` to
`4.00046` for the two models.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_bondval.rst),
[scalar source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_bondval.cpp),
[vector source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_bondval_vec.cpp),
[scalar OPENMP](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_bondval_omp.cpp),
[vector OPENMP](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_bondval_vec_omp.cpp),
[scalar KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_bondval_kokkos.cpp) and
[vector KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_bondval_vec_kokkos.cpp).
