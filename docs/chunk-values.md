# Chunk reductions and spreading values to particles

`chunk_reduce` combines supplied per-owner data by chunk. `spread_chunk_values`
copies labeled per-chunk values back to primary owner order. They use the
standard library and leave State and input data unchanged.

```python
from matterweave import chunk_reduce, spread_chunk_values

labels = (1, 1, 2, 2)
result = chunk_reduce(state, labels, state.velocities, mode='mean')
averages = spread_chunk_values(state, labels, result)
custom = spread_chunk_values(state, labels, {1: (.1, .2, .3)}, default=0.)
```

Data contains one finite real scalar or equal-length numeric row per owner,
including unselected owners. Boolean values are converted to zero/one.
Complex, nonfinite, inconsistent or missing input rows are rejected.
Scalar input has flat result values; row input retains its row structure,
including a one-column row. All input rows are validated before reduction.

Assignments, positive chunk labels, label zero, explicit ordering, gaps and
selected/empty groups follow [chunk kinetic analysis](chunk-kinetics.md).
Modes are sum, min, max and mean. Mean is the arithmetic average of data,
without mass weighting. The result retains labels, selected counts, rows,
column count, scalar/row presentation and mode. Its values property gives
flat scalar values or rows; to_mapping associates them with chunk labels.

Empty sums are zero. Empty min/max/mean values are None, making undefined
statistics explicit. Fixed numeric sentinels are not used. Sum uses
compensated accumulation and an exact-binary-fraction fallback when an
intermediate sum overflows despite a finite final result. Mean forms
normalized terms, with exact-fraction handling for subnormal terms or
overflow, and does not require the unnormalized sum to fit in a float.
Unrepresentable reported results raise ValueError.

## Per-owner spreading

Spreading accepts a ChunkReduction or a mapping from positive label to
scalar/row data. Chunk labels need not be consecutive. Extra unused mapping
entries are allowed. Reduction and receiving ID groups may differ. Owners
outside the receiving group, label-zero owners and missing/undefined values
receive default, which is zero by default. A scalar default repeats across
components; a vector default must match the number of columns.

None mapping values mark a whole row undefined. None components in a
mapping row use the corresponding default component. A completely undefined
or empty mapping takes its output shape from default. A reduction record
retains its known shape even when all rows are undefined. Labels associate
values explicitly, independently of owner storage order or numeric gaps.
The function does not infer molecule identity from chunk row numbers.

Default max_atoms=1000000 and max_chunks=1000000 bound candidate owners and
chunk rows/mapping entries. max_columns=1024 bounds components per data row;
it can be increased explicitly. Input iterators stop when their permitted
row/component counts are exceeded. Unknown groups, invalid labels and
inconsistent row/default shapes raise ValueError.

## Source conventions and validation

Definitions follow the pinned
[reduce/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_reduce_chunk.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_reduce_chunk.cpp),
[chunk/spread/atom manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_spread_atom.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_spread_atom.cpp).
There are no separate accelerator variants of these styles. Native mean
is an additional reduction mode, compared with one-sample
[fix ave/chunk](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_ave_chunk.cpp)
using norm=all and ave=one.

Source initializes minima to 1e20 and maxima to -1e20. Those constants are
returned for empty chunks and can also clip nonempty finite data beyond
the initial bounds. The related global compute reduce and reduce/region
share this initialization. Native min/max use the actual data and undefined
empty results. Source empty means are zero; native empty means are None.
Spreading defaults convert these undefined native results to explicit
numeric fields. Source sequential sums can also overflow before later
cancellation or mean normalization; native finite results are retained.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_values --lmp /path/to/lmp \
  --out benchmarks/results/chunk-values
python3 examples/chunk_values.py --mode mean
```

The [benchmark](../benchmarks/chunk_values.py) retains raw data, decks,
screens, per-owner spread dumps and
[results](../benchmarks/results/chunk-values/results.json). Controls compare
counts and all defined reduction values, and verify the documented source
empty conventions separately before comparing all spread fields. Cases
include scalar/vector/Boolean data, every mode, finite representations,
groups, gaps, empty chunks, independent receiving groups and two dimensions.
Separate audits preserve source fixed-bound min/max, sum/mean overflow and
empty-minimum spreading differences. Independent reductions and mean-spread
sum identities allow for rounding the stored means. Twelve native ensemble
continuations reproduce reductions and spread fields exactly after restart.
