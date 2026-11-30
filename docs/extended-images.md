# Gay-Berne and CHARMM LJ in primitive cells

`PeriodicImages` accepts both `GayBerne` and `CharmmLennardJones`. The
wrapper sums all copies inside each pair's cutoff, without a minimum
cell-size restriction. Typed mixing, Gay-Berne shapes/well depths and
CHARMM's energy switch keep their ordinary definitions.

```python
from matterweave import GayBerne, PeriodicImages

pair = PeriodicImages(GayBerne(((1,1,.1,.2,2.1),),
                              ((1,.8,1.2,.5),)))
```

Gay-Berne self images contribute energy, nonsymmetric center-cell work
and both endpoint orientation torques. Their center force is exactly zero;
one body can still rotate relative to its lattice copies. Both the upper
and lower virial components are retained for pressure and cell dynamics.
The spherical isotropic-well limit agrees with the wrapped LJ model.

CHARMM uses its ordinary switched pair term. Separate weighted 1-4
dihedral energy is unchanged and is not replicated by this wrapper.
Its optimized minimum-image array path is bypassed for image sums so that
orthogonal primitive cells and self images follow the same pair enumeration
as tilted cells. Source-style radial switching and independent typed
ordinary/1-4 parameters retain their existing meanings.

Both models accept [explicit image exclusions](lifted-image-exclusions.md)
through the wrapper. Ordinary inner `SpecialBonds` remains rejected.
Conservative minimization, fixed-cell NVE/NVT and pressure control use the
same kernels, including body torque and lattice virial. Checkpoints embed
the model and graph and continue exactly.

The [benchmark](../benchmarks/extended_images.py) compares one/two-particle
orthogonal/tilted cells with source Gay-Berne and CHARMM LJ, including
self images, trajectories and exact restart. Gay-Berne's rotor splitting
differs between engines, so same-state energy, forces and torques are
reported separately. Native tests check the analytic spherical LJ limit,
Cartesian, quaternion and affine cell derivatives, image exclusions and
NVE/NVT/selected-shear pressure continuation.
[Measurements and reproduction](../benchmarks/results/extended-images/README.md).

The consulted source at revision `06428256f980b63d014d81b9ad973a6141976a1b`
is the [Gay-Berne manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_gayberne.rst),
[`pair_gayberne.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ASPHERE/pair_gayberne.cpp),
the [CHARMM manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_charmm.rst)
and [`pair_lj_charmm_coul_charmm.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_lj_charmm_coul_charmm.cpp).
