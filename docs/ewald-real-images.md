# Screened electrostatic lattice-image sums

PeriodicImages supports EwaldReal and DipoleEwaldReal in primitive cells,
including cutoffs larger than half a periodic face height. It sums the
[screened real-space law](ewald-real.md) over every admitted lattice image;
no reciprocal, self, background or slab correction is added.

```python
from matterweave import EwaldReal, PeriodicImages, ImageSpecialBonds

pair = PeriodicImages(
    EwaldReal(2.1, alpha=.6),
    image_special_bonds=ImageSpecialBonds(
        ((0,1,1,0,0),), lj=(1.,1.,1.), coul=(.3,1.,1.)))
```

The connection joins particle 0 in the primary cell to the copy of particle
1 translated by one first cell vector. It corrects that physical pair and
its reverse, retaining other copies. Ordinary SpecialBonds is rejected for
these finite image sums. See [translated topology](lifted-image-exclusions.md)
for lifted graph paths and self connections. The correction subtracts the
missing bare Coulomb/multipole term from the screened term, strictly inside
cutoff; it does not multiply the screened term by the molecular weight.

For distinct primary particles, every translation is counted once. A self
pair omits zero translation and retains one of each opposite pair. A self
image contributes energy and cell work with exactly zero center force.
Dipolar endpoint torques both act on the primary body and need not vanish.
All nine mechanical work components follow the same energy derivatives.
Orthogonal, tilted and partly periodic cells are supported; nonperiodic
directions have no lattice copies. An open system uses the ordinary pair sum.

max_images bounds the rectangular lattice candidates for each primary pair.
The inner max_atoms and max_pairs also bound owners and admitted image pairs.
The image enumeration requires a finite, positive cutoff square and finite
reciprocal-face ranges. These bounds are checked rather than silently
truncating a lattice sum. Inner neighbor caches remain untouched.

```json
{"style":"periodic_images", "max_images":100000,
 "pair":{"style":"ewald_real", "cutoff":2.1,"alpha":0.6},
 "image_special_bonds":{"bonds":[[0,1,1,0,0]],
                        "lj":[1,1,1],"coul":[0.3,1,1]}}
```

Use dipole_ewald_real with a dipoles type mapping and the usual semiaxes,
quaternions and angular_momenta for permanent multipoles. Scalar and NumPy
runs retain the same native model specification. Supported baths, pressure
control, protocols and complete checkpoints preserve translated topology
and body/force phase without original input files. Matching wrapped full
Ewald equals wrapped real-space plus unwrapped reciprocal-only contributions
when every required bare graph correction lies inside the real cutoff.

The [point input](../examples/ewald_real_images.json),
[body input](../examples/dipole_ewald_real_images.json) and
[runner](../examples/ewald_real_images.py) use a small tilted cell with an
explicit translated connection.

## Source conventions and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[Coulomb manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst),
[dipole manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst),
[kspace manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst),
[neighbor developer manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Developer_par_neigh.rst),
[pair_coul_long.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pair_coul_long.cpp),
[pair_lj_cut_dipole_long.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/DIPOLE/pair_lj_cut_dipole_long.cpp),
[kspace_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/kspace_zero.cpp), and
[npair_nsq.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/npair_nsq.cpp). Source ghost lists include self
images at long cutoffs. Native counts explicit lattice pairs instead and
retains the documented library/series screening convention.

The [benchmark](../benchmarks/ewald_real_images.py) and
[raw results](../benchmarks/results/ewald-real-images/results.json) contain
32 matched static source configurations crossing charge/multipole models,
one/two primary owners, orthogonal/tilted cells, cutoffs and splitting.
Source uses explicit kspace zero and fixed gewald to isolate the pair law.
Separate nine-frame native trajectories check continuation; these are not
source trajectory comparisons. Twelve independent full double-neighbor
sums check energy, forces, torques, all work components and real/reciprocal
partitions with ordinary, lifted-pair and self-connection graphs. Four
Cartesian/orientation/cell derivative controls include one-owner self terms.
Six ensemble controls cover NVE/NVT/NPT for both models. All 50 complete
checkpoint continuations are exact. Source comparisons use no exclusion
weights; translated graphs are checked against the independent lattice
oracle. The [archived report](../benchmarks/results/ewald-real-images/README.md)
records observed numerical errors and reproduction commands.
