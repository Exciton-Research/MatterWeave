# Spatial chunk assignment validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.spatial_chunks \
  --lmp /path/to/lmp --out benchmarks/results/spatial-chunks
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/spatial-chunks.md).

[results.json](results.json) retains 984 matched controls and 2004 source
frames, two separate audits, 21 independent checks and twelve exact native
ensemble continuations. All matched owner labels, counts, original IDs and
tested coordinate fields agree exactly. Raw decks, data, screens, label
dumps, native metadata and source observations remain available.

Controls cover slabs/pencils/bricks, axis permutations, four origin choices,
all discard modes, numeric/mixed/default bounds, reduced/box/lattice units,
all/partial/empty groups, compression, fixed/moving regions, partial/no
periodicity, finite representations, two dimensions and tilted/unwrapped
cells. Static uncompressed cases compare counts and all configured bin
coordinates; compressed cases compare populations and original labels.
Moving-region cases compare owner labels and the current chunk count over
five frames, allowing the output domain to become empty. Those cases do
not compare fixed-size property arrays across changing domains.

The compressed-coordinate audit keeps original bin 3. Source property/chunk
reports the first uncompressed bin's (.25,.25), whereas native retains
the actual (.75,.25). The lattice-bound audit configures only y, spacing
(2,3,4), width .5 and bounds (1,2). Source indexes bounds by dimension-list
position during scaling and produces center 1.75. Native scales physical
y correctly, giving centers 3.75 and 5.25 and the corresponding owner labels.
These audited metadata differences are excluded from matching statistics.

Orthogonal source data omit a zero-tilt line, since its presence makes
LAMMPS treat the domain as triclinic and reject nonreduced bin units even
when all tilts are zero. zero-tilt-style-screen.txt in the first lattice
folder retains that earlier setup failure; it is excluded from comparisons.

Closed half-cell numbering and lattice-bound equations verify original and
compressed labels independently. Twelve point/sphere/body trajectories in
NVE/NVT/NPT/Langevin reproduce bin counts, coordinates, assignments,
compression maps and consuming chunk kinetic observations exactly after
restart, including changing cell sizes.
