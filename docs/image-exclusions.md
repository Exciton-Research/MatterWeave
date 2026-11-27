# Molecular exclusions in small repeating cells

`PeriodicImages(Ewald(...))`, `PeriodicImages(PPPM(...))` and
`PeriodicImages(DipoleEwald(...))` accept `special_bonds`. They sum every
real-space periodic image, retain the primary-cell reciprocal, self and
background terms, and subtract the missing bare interaction for each
connected primary pair once. Periodic copies of that pair remain active.

```python
from matterweave import PeriodicImages, Ewald, SpecialBonds

weights = SpecialBonds([(0,1), (1,2), (2,3)],
                       lj=(1,1,1), coul=(0,0,.5))
pair = PeriodicImages(Ewald(cutoff=3.53, alpha=1.3, kmax=7,
                            special_bonds=weights))
```

```json
{"style":"periodic_images", "pair":{"style":"ewald", "cutoff":3.53,
 "alpha":1.3, "kmax":7, "special_bonds":{"bonds":[[0,1],[1,2],[2,3]],
 "lj":[1,1,1], "coul":[0,0,0.5]}}}
```

Run files also accept the usual top-level `special_bonds`, inherited by
the nested electrostatic model and other eligible interactions. A nonnull
nested selection and a top-level selection cannot both be specified.
The embedded checkpoint model retains the topology and weights, including
across protocol stages after the original input has been deleted.

## Correction and scope

For a graph-connected pair with Coulomb weight `w`, the correction is
`-(1-w)*q_i*q_j/(dielectric*r)`, using its nearest lattice displacement.
For dipoles it subtracts the corresponding bare charge-charge,
charge-dipole and dipole-dipole energy, forces, both torques and full
cell-work tensor. Disabling charge-charge terms retains that selection.
LJ weights do not change an electrostatic model's correction.

The correction is independent of the real-space cutoff and splitting
parameter. It is still applied if the nearest excluded pair is outside
the real cutoff. Native uses the exact nearest lattice displacement and
does not store a selected bond translation. Winding molecules, bonds to a
particular periodic copy, and topology changes that switch that copy
require image-resolved topology and remain unsupported. At a nearest-image
tie the chosen bare correction need not be differentiable.

Finite-cutoff image pairs, including bare/DSF Coulomb and finite dipoles,
still reject molecular exclusions. They need an explicit decision about
which image carries each bond; silently weighting all copies would remove
intermolecular interactions. Ordinary finite pairs can still be composed
with the wrapped long-range model under their existing cell-size limits.
Many-body/reactive periodic image graphs remain separate work.

## Validation and reference conventions

The [reproducible benchmark](../benchmarks/results/image-exclusions/README.md)
uses compact four-site chains in orthogonal and tilted cells, with zero,
fractional and full weights. Zero-stiffness source harmonic bonds define
topology without adding a physical force or energy. Direct Ewald, mesh
electrostatics and rotating dipoles exercise NVE, NVT and NPT, with exact
native continuations. Independent dimer checks verify that the difference
from the full periodic sum is exactly one weighted bare pair, including
forces, torques and cell work, even outside the real cutoff. Lattice
translations of individual particles preserve the result. Tests also
check Cartesian and affine energy derivatives and embedded input parsing.

Source comparisons retain the [long-range numerical differences](longrange-images.md)
in their raw fields. An additional source dipolar difference matters for
zero weights: `pair_lj_cut_dipole_long.cpp` keeps the screened-minus-bare
force/torque but guards the associated energy with `factor_coul > 0`.
Native retains the energy consistent with those forces. A separate
same-state benchmark adds that omitted energy and the known erfc kernel
difference to the unmodified source output. Fractional/full controls do
not need the omitted-energy correction.

Source classifies special neighbors through `Domain::minimum_image_check`,
with Cartesian half-box tests even in a tilted cell, and applies its bare
correction only through the real neighbor list. Its classification can
differ for extended, ambiguous or strongly skew molecules. The comparison
chains have unique compact nearest pairs inside both tests and the cutoff;
they do not establish agreement for winding molecules.

References consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
`doc/src/special_bonds.rst`, `pair_coul.rst`, `pair_dipole.rst`,
`src/KSPACE/pair_coul_long.cpp`,
`src/DIPOLE/pair_lj_cut_dipole_long.cpp` and `src/domain.h`.
