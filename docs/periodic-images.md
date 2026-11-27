# Multiple periodic images for pair models

`PeriodicImages` (`periodic_images`) sums every periodic image inside a
supported pair model's finite or real-space cutoff. This allows small repeating cells
whose interaction cutoff exceeds half the cell width, including one-atom
primitive cells. The ordinary models retain their minimum-image behavior.

```python
from matterweave import PeriodicImages, LennardJones, Cell

cell = Cell((1.3,1.5,1.7), (.2,.1,.15))
pair = PeriodicImages(LennardJones(epsilon=.1, sigma=.2, cutoff=2.1))
```

```json
{"style":"periodic_images", "pair":{"style":"lennard_jones",
 "epsilon":0.1, "sigma":0.2, "cutoff":2.1}, "max_images":100000}
```

Put the wrapper in the run file's `potentials` list, or pass it as a native
potential to scalar/array dynamics or minimization. Different wrapped and
ordinary interactions can be composed in the same system. Choosing image
summation for one model does not change another model's boundary convention.

Supported nested models are `LennardJones`, `LennardJonesMixture`,
`TabulatedPair`, `Morse`, `Buckingham`, `Yukawa`, `SoftPair`,
`Class2LennardJones` and finite-cutoff `Coulomb` (cut, Debye or DSF).
Typed cutoffs, mixing, cutoff shifts and table interpolation retain the
inner model's definitions. Fixed charges retain their ordinary Coulomb
energy/force convention, including DSF's charge-square self term once per
primary cell. Charge providers still reject additional charge-dependent
companions, including a wrapped Coulomb model.

`Ewald`, `PPPM`, `DipoleCut`, `DipoleShiftedForce` and `DipoleEwald` are
also supported. [Long-range and dipole conventions](longrange-images.md)
describe primary-cell corrections, FFT settings and self torque.

## Counting pairs, forces and cell work

For distinct primary particles i<j, every lattice translation of their
relative displacement is tested. For i=j, the zero translation is omitted
and one of each opposite translation pair is counted. The self half is
chosen by a positive first nonzero integer lattice component. Thus

```text
E_cell = sum_(i<j) sum_n U_ij(|x_i-x_j+H*n|)
       + sum_i sum_(n in half lattice) U_ii(|H*n|)
```

Each term is included only strictly inside its applicable pair cutoff.
Only periodic lattice directions may have nonzero translation indices.
With no periodic directions, the wrapper reduces to the finite cluster
pair sum.

Self-image terms contribute energy and `displacement_a * force_b` cell
virial. Their primary-particle force is exactly zero: translating the
particle translates all its copies together. This distinction matters
for primitive-cell pressure and pressure control. A one-atom cubic LJ
cell with only its nearest six images has energy three times the radial
pair energy and one radial `r*F(r)` contribution on each diagonal virial,
despite zero center force.

All forces, energies and six virial components pass through the existing
native kernels. Pressure control re-enumerates images at the current cell,
including the images' lattice contribution to box work. Point/sphere/
ellipsoid centers, their existing ensembles, protocols and checkpoint
continuation use the same wrapper. Central interactions add no intrinsic
particle torque. Dipole models retain both endpoint torques for a self pair;
the primary particle can experience a nonzero image torque.

## Geometry, cost and current scope

The integer search bounds use reciprocal face spacings. For fractional
displacement f, any image within cutoff rc obeys
`abs(f_a+n_a) < rc/face_height_a`. These bounds cover skewed and partly
periodic cells, even when component rounding is not the nearest image.
The final Cartesian distance test removes candidates outside the sphere.
Lattice translations of unwrapped input coordinates preserve the sum.

`max_images` limits the rectangular candidate translation count for a
particle pair, before spherical filtering; its default is 100000. Increase
it explicitly when the intended cell/cutoff needs a larger lattice search.
The implementation enumerates particle pairs and their candidate images
on each evaluation. Inner `skin` caches are bypassed and left untouched;
this is a correctness-oriented native sum, rather than a distributed image
neighbor list. Large particle/image counts require corresponding runtime.

Wrapped Ewald, PPPM and DipoleEwald support [nearest-image molecular
exclusions](image-exclusions.md), subtracting one bare pair while retaining
its periodic replicas. Finite image pairs still reject inner and top-level
`special_bonds`; those require image-resolved topology. Many-body,
reactive and charge-equilibration image
sums, and noncentral models beyond the supported dipole families, remain
outside this wrapper.
Their existing cutoff/minimum-image restrictions remain applicable.

Checkpoints embed the nested pair's complete native specification and
image limit. No callback, mutable lattice state or external input is
needed after restart. The same pair object can be used in an ordinary
evaluation without its neighbor cache being changed by the wrapper.

## Validation and source references

The [reproducible benchmark](../benchmarks/results/periodic-images/README.md)
compares small orthogonal/tilted cells, slabs, wires and one-particle
multiple-shell cells against unmodified LAMMPS, including dynamics,
thermostats, selected pressure control and exact restart.

Independent checks include explicit integer-cube enumeration for skewed
and partly periodic cells, the analytic one-particle energy/virial,
replication into a larger minimum-image cell, particle force and all six
cell-energy derivatives, lattice-shift invariance, cache isolation,
24 body/ensemble restart combinations, charge-provider safeguards and
deleted-input protocol continuation.

The local manuals `doc/src/Developer_par_neigh.rst`, `neighbor.rst`,
`pair_lj.rst`, `pair_class2.rst`, `pair_morse.rst`, `pair_buck.rst`,
`pair_yukawa.rst`, `pair_soft.rst`, `pair_table.rst`, `pair_coul.rst`
and `pair_lepton.rst` were consulted with `src/npair_nsq.cpp`,
`npair_bin.cpp`, `pair_lj_cut.cpp`, `pair_coul_dsf.cpp` and the corresponding
pair kernels, at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026). Source ghost-image counting requires no force, energy or
virial correction. The benchmark documents explicit-formula source
controls for cutoff variants and the polynomial table cases. Source DSF
uses an interior erfc polynomial while native uses exact erfc; raw results
and separate analytically corrected same-state checks retain that difference.
