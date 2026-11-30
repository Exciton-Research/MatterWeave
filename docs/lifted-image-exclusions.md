# Molecular exclusions for specific periodic copies

`ImageSpecialBonds` labels every bond with an integer lattice translation.
Pass it as `PeriodicImages(..., image_special_bonds=topology)` to distinguish
different copies of the same primary particles, including self images.

```python
from matterweave import ImageSpecialBonds, LennardJones, PeriodicImages

graph = ImageSpecialBonds(((0, 1, -1, 0, 0),),
                         lj=(0., 0., .5), coul=(0., 0., .5))
pair = PeriodicImages(LennardJones(.1, .2, 2.1), image_special_bonds=graph)
```

Each `(a,b,nx,ny,nz)` edge joins `x_a` to `x_b+H*n`, where the columns of
`H` are cell lattice vectors. Reverse edges are automatic. Shortest paths
of one, two and three bonds assign the independent LJ and Coulomb factors.
Paths retain accumulated translations, so a periodic chain can exclude
nearby self copies without excluding every copy. Duplicate/reversed edges,
zero-shift self bonds, unknown IDs and shifts along open directions fail.
Nonzero-shift self bonds are valid.

Labels refer to stored unwrapped positions. Dynamics and affine cell motion
preserve them. If input coordinates change by integer cell translations,
update labels with `graph.translated({particle_id:(nx,ny,nz), ...})`.
It uses `n_new=n_old+translation_a-translation_b` to preserve physical bonds.
Independent wrapping without updating labels changes the graph.

Supported finite pair kernels apply factors only to the selected copy.
DSF retains its screened-minus-bare convention and primary-cell self term.
Ewald/PPPM and permanent dipolar solvers subtract each missing bare pair,
including outside the real cutoff. Self-image corrections contribute
energy, full cell work and both endpoint dipole torques, with zero center
force. Reciprocal, ordinary self and background terms remain once per
primary cell. Long-range QEq uses these corrections in its charge Hessian.

Ordinary inner `special_bonds` and image topology cannot be combined.
The [nearest-pair convention](image-exclusions.md) remains available for
compact molecules. This graph selects pair exclusions; it adds no bond
energy and supplies no many-body/reactive image graph.

Run files put `"image_special_bonds":{"bonds":[[0,1,-1,0,0]],
"lj":[0,0,0.5],"coul":[0,0,0.5]}` beside `pair` inside the wrapper.
Checkpoints embed these labels/factors; protocols continue exactly after
deleting the input. Tests cover all finite kernels, DSF, charge/dipole
long-range corrections, meshes, charge Hessians, self-image torques,
Cartesian/cell derivatives and an analytic one-site chain.

The [benchmark](../benchmarks/lifted_image_exclusions.py) compares primitive
two-site graphs with explicitly bonded 126-atom LAMMPS supercells in
orthogonal and tilted geometries. All 20 trajectories continue exactly.
Source Ewald's erfc approximation remains in raw results and is accounted
for separately in same-state comparisons. Source only corrects excluded
pairs in its real neighbor list; matched Ewald controls keep excluded
shells inside that cutoff. [Measurements and reproduction](../benchmarks/results/lifted-image-exclusions/README.md).

References consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [special bonds manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/special_bonds.rst),
[`npair_nsq.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/npair_nsq.cpp),
[`npair_bin.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/npair_bin.cpp)
and [`pair_coul_long.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pair_coul_long.cpp).
Lifted paths are a native extension; source atom-ID special lists do not
represent arbitrary primitive winding graphs.
