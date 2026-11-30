# Typed radial mixtures and Born ionic pairs

Uniform [Mie](mie.md) children are also supported, including noninteger
powers, stable close-exponent evaluation and independent child cutoffs.
Custom [expression pairs](pair-expressions.md) add analytic distance
formulas and source Lepton Pair/PairIJ coefficient import.

`RadialMixture` / `radial_mixture` assigns an explicit radial model to
each type pair. Its `pairs` rows are `(type1,type2,pair)`, where Python
accepts a model object or a native specification, and JSON uses a nested
specification. Supported children are `Morse`, `Buckingham`, `Yukawa`,
`SoftPair` and `BornMayerHuggins`. Different pairs can use different laws,
parameters, cutoffs and cutoff shifts. All used pairs must be explicit;
no mixing rule or type selection is inferred.

```json
"potentials":[
  {"style":"radial_mixture", "pairs":[
    [1,1,{"style":"morse","depth":0.4,"alpha":1.2,"length":1.1,"cutoff":2.7}],
    [1,2,{"style":"born","amplitude":2,"rho":0.4,"sigma":0.8,
          "dispersion":0.3,"repulsion":0.1,"cutoff":3.2}],
    [2,2,{"style":"yukawa","amplitude":-0.3,"kappa":0.8,"cutoff":3}]
  ]}
]
```

Child models retain their existing parameter validation and `cutoff_mode`
(`none`, `energy_shift` or `force_shift`). Set `search` and `special_bonds`
on the mixture; nondefault child search or child molecular topology is
rejected. LJ molecular weights apply to the selected pair energy and
force. `PeriodicImages` supports complete primitive-cell sums and
image-resolved topology, including self-image cell work.

Nested children are embedded in native specifications, protocols and
checkpoints. All models supply analytic Cartesian forces and conservative
cell work and can compose with charge-dependent potentials. They use the
standard-library engine and the existing general NumPy evaluation path;
this feature does not imply a new optimized or distributed kernel.

## Born-Mayer-Huggins

`BornMayerHuggins` / `born` uses

```text
U = amplitude*exp((sigma-r)/rho) - dispersion/r^6 + repulsion/r^8
```

Rho is positive; amplitude, sigma, dispersion and repulsion are finite
signed parameters. Native distance and energy units are retained. It has
the same `cutoff`, `cutoff_mode`, `search` and `special_bonds` options as
the other uniform radial models. The default is an unshifted cutoff.
Inverse-power cores reject coincidence. A nonzero exponential force also
has no unique direction at coincident centers.

Add an existing `Coulomb`, `Ewald` or `PPPM` model explicitly for ionic
electrostatics. For example, a Born radial mixture plus Ewald supplies the
non-Coulomb and electrostatic components of source `born/coul/long`.
Different radial cutoffs remain independent of the Coulomb cutoff. Tail
corrections and density-dependent energy terms are not added.

## Source coefficient import

`LammpsData.radial_pairs(style, cutoff=None, cutoff_mode="none", kappa=None)`
reads a complete PairIJ table or a single-type diagonal table. Source
styles `morse`, `buck`, `born`, `yukawa` and `soft` map to the native child
parameters without unit conversion. Per-row cutoffs take precedence over
the supplied cutoff. Yukawa requires an explicit global kappa; other
styles reject an unused kappa. Use the result as `RadialMixture(data.radial_pairs(...))`.

Run-file imports select `"style":"radial_mixture"` with
`"lammps_coefficients":"born"` (or another source style), optional
`cutoff`, `cutoff_mode` and Yukawa `kappa`. Those import options are
expanded into individual children. Explicit `pairs` and imported
coefficients cannot be combined. General source hybrid coefficient
assignment is not inferred; supply the desired nested children explicitly.

## Validation and reference differences

[Archived benchmark](../benchmarks/results/radial-mixtures/README.md)
compares 42 source controls, 462 frames and 54 exact continuations. It
covers five pure typed families, three-species hybrid assignments, Born
plus Ewald, individual cutoffs, both source energy-shift choices,
orthogonal/triclinic/partial cells and primitive Born self images.
Native reads back source-written PairIJ coefficients; their retained
parameters reproduce the short-range energies exactly in these controls.

For ordinary radial interactions, maximum trajectory force/energy
differences are 1.03e-14/3.56e-15. At identical coordinates forces agree
within 1.78e-15. Independent direct radial sums differ by at most
1.78e-15 in energy and 8.89e-16 in force. Six energy refinements produce
drift ratios between 3.99839 and 4.00012 when halving dt.

The Born/Ewald source uses an approximate real-space erfc polynomial and
rounded Gaussian force prefactor. Its raw energy/force differences reach
5.36e-7/1.15e-7. Accounting independently for those terms leaves residuals
below 9.16e-15/7.88e-15; raw values remain in the archive. Native retains
the library erfc and its conservative derivative. Reciprocal kmax=16
makes the native cubic/source spherical truncation difference negligible;
both use the same specified real-space cutoff and alpha.

Tests also cover analytic Born derivatives, signed parameters, affine
work, per-child cutoffs, invalid tables, molecular weights, primitive
images and imported protocol continuation after deleting source files.
The soft law now returns exactly zero force at its cutoff, preserving
the smooth overlapping-center limit when force shifting is selected.

References: LAMMPS manuals
[Born](https://docs.lammps.org/pair_born.html),
[Morse](https://docs.lammps.org/pair_morse.html),
[Buckingham](https://docs.lammps.org/pair_buck.html),
[Yukawa](https://docs.lammps.org/pair_yukawa.html),
[soft](https://docs.lammps.org/pair_soft.html), source `src/pair_born.cpp`,
`src/pair_morse.cpp`, `src/pair_buck.cpp`, `src/pair_yukawa.cpp`,
`src/pair_soft.cpp`, `src/KSPACE/pair_born_coul_long.cpp` and
`src/ewald_const.h`, revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026).
