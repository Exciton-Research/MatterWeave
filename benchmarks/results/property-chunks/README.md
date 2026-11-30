# Type, molecule and property chunk validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.property_chunks \
  --lmp /path/to/lmp --out benchmarks/results/property-chunks
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/property-chunks.md).

[results.json](results.json) retains 1404 matched controls and 3564 source
frames, six separate audits, 27 independent checks and twelve exact native
ensemble continuations. All matched chunk counts, owner labels and derived
populations agree exactly. Raw decks, data, screens, owner dumps and native
metadata remain available.

Controls include type domains with declared unused rows, supplied molecule
IDs, sparse/fractional properties, groups, empty selections, compression,
both safe limit orders, exact empty padding, fixed/moving regions, two
dimensions and tilted/unwrapped coordinates. Moving cases compare five
frames, allowing the current domain to become empty. Source original-ID
arrays for expanded exact padding are not read; native padding is explicit
None metadata with zero population.

Two audits preserve source promotion of nonpositive raw IDs during
compression: numeric (-1.9,.9,1.9,2.9) gives source (1,2,3,4) versus native
(0,0,1,2); molecules (0,5,5,9) give source (1,2,2,3) versus native (0,1,1,2).
Two limit audits use original labels (10,10,20,30) and limit 2. Both source
keyword orders report Nchunk=2 with labels (1,1,2,3), including an invalid
last label. Native follows the documented order: before compression drops
all four originals, while after compression gives (1,1,2,0).

The large-integer audit supplies distinct exact Python integers 2**60+1
and 2**60+2. Native retains two identities. Source's numeric variable and
double-to-int pipeline collapses them into one compressed chunk. The final
audit preserves source openflag selection of all owners rather than the
enclosed region. Only per-owner labels and declared chunk counts are
queried in these comparisons.

Twenty-four closed limit-domain checks verify original/compressed order,
discard rules, max/exact limits and None padding independently. Three exact
integer checks span 32-bit, 53-bit and 60-bit boundaries. Twelve
point/sphere/body NVE/NVT/NPT/Langevin continuations reproduce types,
molecules, current numeric-property assignments, moving-region selections
and consuming chunk kinetics exactly after restart.
