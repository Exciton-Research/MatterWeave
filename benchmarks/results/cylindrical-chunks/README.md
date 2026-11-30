# Cylindrical chunk assignment validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.cylindrical_chunks \
  --lmp /path/to/lmp --out benchmarks/results/cylindrical-chunks
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/cylindrical-chunks.md).

[results.json](results.json) retains 2036 matched controls and 4072 source
frames, six separate audits, 56 independent checks and twelve exact native
ensemble continuations. All matched labels, counts, original IDs and tested
coordinate fields agree exactly. Raw decks, data, screens, owner labels and
native/source metadata remain available.

Controls cover three axes, radial/axial ordering, finite representations,
groups, bounds/origins, all discard modes, explicit Cartesian radial images,
compression, three unit systems, regions and tilted/unwrapped cells.
Uncompressed controls compare radial/axial coordinates; compressed controls
compare populations and original IDs. Matched lattice cases use unit first
perpendicular spacing and zero radial center to isolate the separate
anisotropic radial-scaling audit.

Planar native inputs are compared against equivalent 3D source slabs
centered on z=0. source_dimension and native_dimension record this explicitly
for every control. The pinned source rejects all three cylinder axes in
dimension 2: its argument reader rejects z, while its constructor requires
z and rejects x/y. The three rejection decks/screens are preserved in the
planar-restriction audit. rejected-2d-source-screen.txt in the first planar
control also retains the earlier direct 2D setup attempt.

Two norm audits use scales 1e-200 and 1e200. Source squared radial distances
produce labels (1,1); native hypot retains (3,7), including the axial slab.
The tilted-primary audit has lengths (8,8,8), xy=4 and owner (10,7,2).
Source independently remaps perpendicular x to 2; native retains physical
primary x=10 with radial_images='none', giving source/native labels 3/7.

The lattice audit uses spacing (2,3,4), z axis, center (1,1) and radii
(.125,1.5). Source's cylinder-specific radial scaling branch is unreachable;
it reports (14,14,14,14), while native properly converted geometry gives
(6,6,2,10). The radius-limit audit repeats four source processes with radial
pbc enabled, radius 5 and perpendicular box lengths 8. All accept the input
because the source checks sradmax rather than cradmax; native checks the
actual cylinder radius and rejects it. These differences are excluded from
matching errors.

Closed Cartesian cylinder grids, selected compression and extreme unit
changes provide independent checks. Twelve point/sphere/body trajectories
in NVE/NVT/NPT/Langevin reproduce geometry, labels, metadata and consuming
chunk kinetics exactly after restart, across all axes and both image modes.
