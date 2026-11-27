# Primitive-cell charge and dipole simulations

`PeriodicImages` supports native `Ewald`, `PPPM`, `DipoleCut`,
`DipoleShiftedForce` and `DipoleEwald`. Real-space cutoffs can exceed half
the cell width, including for one-site charged or polar primitive cells.
The existing solvers retain their ordinary behavior when used directly.

```python
from matterweave import PeriodicImages, Ewald, PPPM, DipoleEwald

charges = PeriodicImages(Ewald(cutoff=4.5, alpha=1.5, kmax=8))
mesh = PeriodicImages(PPPM(cutoff=4.5, alpha=1.5,
                          mesh=(32,32,32), order=8))
polar = PeriodicImages(DipoleEwald(4.5, [(1,.02,-.03,.04)],
                                 alpha=1.5, kmax=8))
```

```json
{"style":"periodic_images", "pair":{"style":"pppm", "cutoff":4.5,
 "alpha":1.5, "mesh":[32,32,32], "order":8}}
```

[Image geometry and candidate limits](periodic-images.md) are shared with
the finite central pairs. Ewald/PPPM/DipoleEwald still require fully
periodic cells and either neutrality or an explicit neutralizing background.
Finite DipoleCut/ShiftedForce also support partly periodic cells.
[Molecular exclusions](image-exclusions.md) are supported for wrapped Ewald,
PPPM and DipoleEwald through one nearest-image bare correction; topology
that selects a particular periodic copy remains unsupported.

## Real sums and primary-cell terms

The wrapper changes real-space neighbor enumeration. Every charge image
of `q_i*q_j*erfc(alpha*r)/r` inside the cutoff is included, with
distinct-particle and self-half counting. Reciprocal sums/FFTs, charge and
dipole self corrections, and background terms are evaluated once for the
primary cell, independently of the number of real images.

PPPM retains its existing assignment, FFT and differentiation settings.
Its original real-space cache cannot represent image translations, so
wrapped evaluations bypass it and leave it untouched. Reciprocal-spectrum
caching remains available. Cutoff, splitting and reciprocal resolution
still require convergence; image summation does not choose an accuracy.
The [ordinary mesh differentiation conventions](mesh-electrostatics.md)
apply: analytic differentiation gives the mesh-energy gradient, while ik
preserves total momentum to roundoff and converges to the same continuum
result as the mesh is refined.

## Dipole self torque and body dynamics

Moments use the existing [ellipsoid/quaternion representation](dipoles.md),
with equal semiaxes for spherical rotors. Image copies share their primary
orientation. A self-image pair has zero primary center force, but both
endpoint moment derivatives act on that orientation. Their torques add
and can be nonzero in an anisotropic lattice.

The charge-charge, charge-dipole, dipole-dipole, switching and dielectric
conventions remain those of the inner model. Its generally nonsymmetric
cell-work tensor, including lower shear components, passes through the
wrapper. An upper-triangular cell rate performs work against the transposed
moment, so shear control retains those lower components.

Native scalar/array composition, rotating-body ensembles, protocols and
checkpoints retain the nested model and actual forces/torques. The shared
array body integrator also initializes default zero angular momentum with
the same arithmetic as explicit zeros and checkpoint-loaded momentum.
Continuation remains exact when image torque creates spin from rest.

## Validation and source conventions

The [reproducible benchmark](../benchmarks/results/longrange-images/README.md)
records 56 cases, 368 snapshots and 56 exact continuations. Cases cover
direct/mesh charges, finite/shifted/Ewald dipoles, tilted cells, single-site
lattices, dipolar wires, thermostats, pressure control and static backgrounds.
Independent tests check CsCl Madelung energy, splitting invariance with
background, and cubic conducting dipole energy `-2*pi*mu^2/(3*V)`.
The latter has zero force/torque and virial trace three times its energy.
Mesh refinement approaches the same Madelung limit. Anisotropic single-site
tests additionally check nonzero self torque and cell-energy derivatives.

Raw source trajectories are retained. Source coul/long approximates
interior erfc and rounds 2/sqrt(pi); dipole/long approximates erfc but
uses exact Gaussian prefactors. Native uses exact functions. Separate
same-source-state checks apply those known kernel differences to source
energy, force, torque and virial. Finite dipole cut/shifted-force controls
require no correction. PPPM is compared with source direct Ewald, so its
remaining discrepancy measures mesh approximation.

Standard source Ewald subtracts background energy but omits its diagonal
global virial. Native includes its volume derivative. Static background
controls retain the raw pressure difference and separately add that
source term for derivative-consistent comparison. The dipolar solver's
earlier [background conventions](dipole-ewald.md) also remain applicable.
Source dipole DLM and native rigid-rotor splitting can have small trajectory
differences; matched-state checks compare the force law at identical
positions and moments.

The local manuals `doc/src/kspace_style.rst`, `kspace_modify.rst`,
`pair_coul.rst`, `pair_dipole.rst` and `Developer_par_neigh.rst` were
consulted with `src/KSPACE/pair_coul_long.cpp`, `ewald.cpp`, `pppm.cpp`,
`ewald_disp.cpp`, `src/DIPOLE/pair_lj_cut_dipole_long.cpp`,
`pair_lj_cut_dipole_cut.cpp`, `pair_lj_sf_dipole_sf.cpp` and
`src/ewald_const.h`, at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
This adds complete real-image sums to the existing direct dipolar solver;
FFT dipolar solvers and many-body/reactive image graphs remain separate work.
