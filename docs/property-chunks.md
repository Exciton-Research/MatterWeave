# Chunk labels from types and supplied properties

`property_chunks` derives nonspatial labels from State types, explicit
molecule IDs or a numeric property per owner. Labels feed chunk analysis
functions and retain their original identities after compression.
The standard-library calculation leaves State unchanged.

```python
from matterweave import property_chunks, chunk_kinetics

types = property_chunks(state, type_count=5)
clusters = property_chunks(state, cluster_ids, compress=True)
molecules = property_chunks(imported.state, imported.molecule_ids,
                             style='molecule', compress=True)
thermal = chunk_kinetics(state, clusters.assignments, chunks=clusters.labels)
```

Without values, default style is type; with values, it is values. Explicit
style='molecule' requires one nonnegative integer ID per owner, for example
the molecule_ids retained by [LAMMPS data import](system-import.md). State
does not infer molecules from bonds. Type chunks use the global type domain,
defaulting to max(State.types); optional type_count includes declared unused
types and cannot omit an occupied type. Numeric property values truncate
toward zero. Integer inputs retain their exact identities, including above
2**53; converting them to floating values first would discard that information.
All primary rows are validated, including unselected ones.

Only selected ids and owners in optional region contribute. Region selection
follows [region kinetic analysis](region-kinetics.md), including moving
regions, State.step and explicit step overrides. Values/molecule chunks
derive their original maximum from this current selection. Uncompressed
empty selections have a one-row domain; type chunks retain their declared
domain. Compressed empty selections have no rows unless an exact limit
adds empty padding.

Nonpositive numeric labels and molecule ID zero are out of range. Default
discard='yes' excludes them. discard='no' assigns an out-of-range owner to
the current last chunk. This also applies when limits reduce the domain;
group/region exclusions remain zero. Unlike spatial bins, mixed discard
has no meaning here and is rejected.

`PropertyChunks` records contributing ids, primary-order assignments,
original_labels, counts and style. Its labels property gives the consecutive
output domain. Without compression, original_labels enumerates the domain,
including holes. compress=True keeps populated positive original labels,
sorts them and maps onto 1..N. Numeric averages, mass weighting and force
evaluation are not part of assignment.

## Limits and their order

limit=None or zero imposes no limit. A positive integer limit combines with
limit_mode='max' (default) or exact. Max caps the number of chunks; exact
sets it, adding empty rows if necessary. An exact compressed domain that
outgrows the populated originals uses None for each padded original_label.
Counts for those rows are zero, so downstream chunk functions can preserve
them safely.

With compression, limit_order='after' (default) applies to consecutive
compressed IDs. For original values (10,10,20,30), compression followed by
limit=2 gives labels (1,1,2,0) with default discard, or (1,1,2,2) with no.
The retained originals are (10,20); the last row can absorb additional
originals when discard=no.

limit_order='before' first limits original IDs, then compresses surviving
IDs. With the same values and limit=15, default discard gives (1,1,0,0)
and original (10,). discard=no maps values above 15 to original ID 15,
giving (1,1,2,2) and originals (10,15). An exact limit then pads the final
domain if needed. Without compression, order does not change the result.

Default max_atoms=1000000 bounds selection and max_chunks=100000 bounds the
final output domain. Sparse integer IDs can be arbitrarily large with
compression; they do not require allocating up to the largest original ID.
Without compression, an excessive domain fails before allocation. Fields
are consumed with a finite row bound. Invalid values, declared types,
limits, groups and options raise ValueError. Each call recomputes labels;
it does not install a persistent-ID or averaging schedule.

## Source comparisons and explicit differences

Definitions and limit order follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_atom.rst)
and were checked against the
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_atom.cpp).
No accelerator variant of this compute exists in the pinned tree.

The pinned implementation differs from those documented rules in several
reproduced cases. Its compression map includes nonpositive raw IDs, promoting
them to positive chunks. Negative/zero numeric values and molecule ID zero
therefore appear as chunks in source audits, while native follows the
documented discard rule. Source also applies a limit without enforcing it
on compressed per-owner labels: an audit reports Nchunk=2 with labels
(1,1,2,3), for both keyword orders. Native applies the requested domain and
order, keeping every positive assignment within its returned labels.

Two exact supplied integers above 2**60 remain distinct natively. Source's
numeric variable/double-to-int route collapses them into one chunk in the
archived case. Open-region matching also preserves the source all-owner
behavior documented in [region kinetics](region-kinetics.md); native retains
the enclosed-volume convention. These six audits are excluded from ordinary
matching statistics. Exact-limit padding is represented explicitly natively;
source original-ID arrays for such padding are not used for comparison.

```sh
PYTHONPATH=. python3 -m benchmarks.property_chunks --lmp /path/to/lmp \
  --out benchmarks/results/property-chunks
python3 examples/property_chunks.py --compress
```

The [benchmark](../benchmarks/property_chunks.py) retains raw decks, data,
screens, owner labels and [results](../benchmarks/results/property-chunks/results.json).
Controls compare current chunk count, all owner labels and populations
derived from those source labels. They cover types with unused declarations,
molecules, sparse/fractional properties, groups, regions, five-step moving
selection, both limit orders, empty exact padding, two dimensions and
tilted/unwrapped cells. Independent checks use closed limit domains and
exact large integers. Twelve native ensemble continuations reproduce
assignment metadata and consuming chunk kinetics exactly after restart.
