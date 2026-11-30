# Spherical shell labels for chunk analysis

`spherical_chunks` assigns owners to concentric shells with equal radial
width. Its labels feed the existing chunk analysis functions. It uses the
standard library and reads a snapshot without changing state or charges.

```python
from matterweave import spherical_chunks, chunk_kinetics

shells = spherical_chunks(state, (3., 3., 2.), (.25, 3.), 4)
kinetics = chunk_kinetics(state, shells.assignments, chunks=shells.labels)
print(shells.coordinates, shells.counts, kinetics.temperature)

occupied = spherical_chunks(state, (.375, .375, .25), (.03125, .375), 4,
                            units='reduced', periodic=True, compress=True)
```

`center` contains three finite components; `radii=(inner,outer)` must be
increasing and nonnegative. `bins` is a positive integer. Default units='box'
uses physical distances and can operate without a cell when periodic=False.
units='reduced' transforms the center by the full cell and scales both radii
by the cell's x length. units='lattice' requires explicit positive x/y/z
spacings: center components scale separately, while both radii scale by x.
Spheres remain physically spherical in tilted cells. Native also accepts
explicit box/lattice coordinates in tilted cells; source requires reduced
units there. Its default units are lattice, while native defaults to box.

Periodic owners first fold to the actual primary cell. With periodic=False,
the radius is the ordinary distance from that primary position to center.
With periodic=True, the radius uses the closest image of the actual cell,
including tilted lattice vectors. The outer radius must not exceed half
the box length in any periodic active dimension. Arbitrary unwrapped owner
images and center images are supported. Nonperiodic directions do not fold.

Shell labels increase outward. Interior radial boundaries belong to the
outer neighboring shell; the exact outer edge lies outside the last shell.
discard='yes' excludes owners below inner or at/above outer radius. The
default mixed and alternative no clamp them into the first/last shell.
Only selected `ids` and owners inside optional `region` contribute; other
owners always receive zero. Region selection follows
[region kinetic analysis](region-kinetics.md), including moving regions,
State.step and explicit step overrides.

Default dimension=3 uses all components. dimension=2 requires zero center
and selected-owner z coordinates, and zero cell xz/yz tilts. Its periodic
radius check ignores the inactive z box length. The result describes radial
labels; it does not infer area or volume normalization from dimension.

`SphericalChunks` contains contributing ids, primary-order assignments,
original_labels, physical radial midpoint coordinates, counts, physical
center, all radial_edges, periodic and dimension. Its labels property
returns the consecutive output domain. Compression follows
[spatial chunks](spatial-chunks.md): populated original labels sort onto
1..N and coordinates retain their actual original shells. Empty compressed
selections have no rows and all-zero assignments. Each call recomputes
membership; no persistent chunk schedule or stored references are implied.

Distances use hypot, avoiding component-square overflow and underflow.
Edges use divided indices to avoid a large index-times-radius
intermediate. Default max_atoms=1000000 bounds the selection and
max_chunks=100000 bounds the original shell count before compression.
Unrepresentable geometry, indistinguishable requested edges and invalid
options raise ValueError. Shell volumes do not have to be representable
to compute labels and radial coordinates.

## Source comparisons and explicit differences

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_atom.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_atom.cpp).
No accelerator variant of this compute is present in the pinned tree.

Source radial periodic distance folds each Cartesian component by its
corresponding box length, even for a tilted box. Native uses the closest
actual lattice image. With lengths (8,8,8), xy=4, origin zero and owner
(3.95,7.9,0), the closest image is (-.05,-.1,0); source instead measures
(3.95,-.1,0). A four-shell radius-4 audit assigns native shell 1 and source
shell 4. This difference is excluded from ordinary matching statistics.

Source setup can also reassign original spherical bins using the already
compressed Nchunk. In a reproduced two-owner selection, it drops one owner
at step zero, then restores the correct label at step one. A dedicated audit
preserves the full three-frame sequence. Ordinary static controls compare
steps one and two; their setup frames remain archived and excluded from
matched-frame totals. Native uses the configured shell count on every call.

Two range audits use length scales 1e-200 and 1e200. Source squared norms
collapse or overflow, assigning both owners to shell 1. Native assigns
shells 2 and 4 from their finite physical radii. Compressed source
property/chunk coordinates also retain the prefix behavior documented by
the [rectangular-bin audit](spatial-chunks.md); ordinary compressed controls
compare counts and original IDs, with midpoint coordinates checked for
uncompressed controls.

```sh
PYTHONPATH=. python3 -m benchmarks.spherical_chunks --lmp /path/to/lmp \
  --out benchmarks/results/spherical-chunks
python3 examples/spherical_chunks.py --compress
```

The [benchmark](../benchmarks/spherical_chunks.py) retains raw decks, data,
screens, all setup/final owner labels and
[results](../benchmarks/results/spherical-chunks/results.json). Controls
cover representations, groups, empty/compressed selections, all discard
modes, three unit systems, periodic edges, tilted/unwrapped cells and two
dimensions. Closed shell boundaries and unit changes supply independent
checks. Twelve native point/sphere/body ensemble continuations reproduce
shell geometry, labels, compression metadata and consuming chunk kinetics
exactly after restart.
