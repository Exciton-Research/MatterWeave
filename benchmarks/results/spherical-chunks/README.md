# Spherical chunk assignment validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.spherical_chunks \
  --lmp /path/to/lmp --out benchmarks/results/spherical-chunks
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/spherical-chunks.md).

[results.json](results.json) retains 684 matched controls and 1368 matched
source frames, four separate audits, 21 independent checks and twelve exact
native ensemble continuations. All matched owner labels, populations,
original IDs and tested radial coordinates agree exactly. Raw decks, data,
screens and all three source frames per control remain available, including
2052 setup/measurement frames in ordinary controls.

Ordinary static comparisons use steps one and two; setup frames at zero are
retained and excluded from matched totals. Controls include finite particle
representations, selected/empty groups, compression, every discard mode,
box/reduced/lattice units, periodic edges, tilted/unwrapped cells and two
dimensions. Compressed comparisons check counts and original IDs; radial
midpoints are compared for uncompressed cases.

Two norm audits use owner radii .5*scale and 1.5*scale, outer radius 2*scale
and four shells, for scale=1e-200 and 1e200. Source component squaring
underflows/overflows, giving labels (1,1). Native hypot retains (2,4),
without requiring the shell volumes to be representable.

The tilted-distance audit has lengths (8,8,8), xy=4 and center zero.
For owner (3.95,7.9,0), native finds (-.05,-.1,0) in the actual lattice;
source's independent Cartesian wrapping retains (3.95,-.1,0). Their
shell labels are 1 and 4 respectively.

The compressed-setup audit selects owners 0 and 2 in the skew fixture.
Source labels are (0,0,1,0) at zero, then (2,0,1,0) at steps one/two,
matching native only after setup. Source atom2binsphere checks original
bin indices against the already compressed Nchunk when reassigning during
setup. Native always uses the configured shell count. The existing
rectangular compressed-coordinate audit also applies to the shared source
property/chunk coordinate indexing.

Closed radial boundaries, explicit compression and reciprocal unit changes
provide independent checks. Twelve point/sphere/body NVE/NVT/NPT/Langevin
continuations reproduce shell geometry, labels, metadata and consuming
chunk kinetics exactly after restart and changing cell sizes.
