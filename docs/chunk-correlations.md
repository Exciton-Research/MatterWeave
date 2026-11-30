# Fixed-reference chunk displacement and velocity correlations

`chunk_reference` captures labeled chunk COM positions and velocities.
`chunk_correlations` compares a later snapshot with that explicit reference,
returning displacement vectors and four-component MSD/VACF rows per chunk.
These standard-library observations do not change or integrate state.

```python
from matterweave import chunk_reference, chunk_correlations, ChunkReference

labels = (1, 1, 2, 2)
reference = chunk_reference(initial_state, labels)
result = chunk_correlations(current_state, labels, reference)
print(result.mean_squared_displacements, result.velocity_autocorrelations)

# Save this JSON-compatible object alongside the trajectory checkpoint.
saved = reference.to_dict()
restored = ChunkReference.from_dict(saved)
```

The first three MSD entries are squared x/y/z COM displacements; the fourth
is their sum. These are squared displacements of the mass center, rather
than averages of individual squared displacements. Internal motion can
therefore give zero chunk MSD. VACF rows contain current VCM times initial
VCM in each Cartesian component and their sum. At the reference snapshot,
MSD is zero and VACF is the actual VCM component squares, without unit
normalization. MSD units are distance squared; VACF units are velocity
squared. No time averaging or running reference is implied.

Assignment and ID selection follow [chunk kinetic analysis](chunk-kinetics.md).
Label zero excludes owners. Reference capture defaults to all positive
labels, including empty selected chunks; explicit chunks can preserve gaps
and additional empty rows. Queries default to the reference's chunk order
and label domain. An explicit reordered chunks list is supported. Entries
match by label and owners by ID, independently of storage order.

Chunk labels, selected owner IDs and corresponding masses must remain
consistent with the reference. Changes raise ValueError, including a
temporarily populated/emptied chunk. This deliberately enforces the physical
membership assumption stated by the source manuals. Source checks only
the number of chunks and otherwise relies on the caller to preserve their
meaning. Shape, orientation, charge and type do not enter these COM-only
observations. Intrinsic finite-particle spin is excluded.

## Numerical conventions and saved references

Positions are unwrapped, with no minimum-image folding. Reference entries
retain a highest-mass owner anchor (lowest ID on a tie) and local COM
offset separately, plus the
COM velocity, sorted owner IDs and masses. Their center property returns
the rounded world COM. Displacement sums the anchor and offset differences
together, preserving collective motion smaller than the ULP of a large
world origin. It can therefore retain a displacement even when two rounded
COM properties are equal.

Mass-weighted dimensional terms are formed with binary exponents, avoiding
premature underflow of a normalized mass ratio. The total dimensional mass
and unused inertia or kinetic energy do not have to fit in a float. Equal
velocity components preserve their input exactly; subnormal weighted terms
use exact binary fractions before rounding the mean. Compensated sums use
an exact-fraction fallback when intermediate signed sums overflow despite
a finite result. Reported float components still have ordinary finite-range
and rounding limits; unrepresentable results raise ValueError.

The immutable reference carries its capture step. Results retain current
and reference steps; the functions do not infer physical elapsed time.
Reference files use to_dict/from_dict with an explicit format version.
Unknown formats, duplicate labels/owners, invalid masses or malformed
vectors are rejected. Default max_atoms=1000000 and max_chunks=1000000
bound capture/query selections and reference-file loading.

The reference is separate from an MD checkpoint. Save reference.to_dict()
as JSON and restore it for subsequent observations; recapturing from the
restart frame would change the time origin. This provides an explicit
counterpart of the source requirement to reuse a compute ID so its stored
reference fix is restored.

## Source references and validation

Definitions follow the pinned
[MSD/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_msd_chunk.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_msd_chunk.cpp),
[VACF/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_vacf_chunk.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_vacf_chunk.cpp).
There are no separate accelerator variants of these chunk computes.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_correlations --lmp /path/to/lmp \
  --out benchmarks/results/chunk-correlations
python3 examples/chunk_correlations.py --save-reference reference.json
```

The [benchmark](../benchmarks/chunk_correlations.py) retains raw decks,
screens, explicit references and
[results](../benchmarks/results/chunk-correlations/results.json). Matched
controls include initial lag zero, force-free and constant-force COM
trajectories, finite particle representations, tilted/unwrapped cells,
groups, gaps, empty chunks and two dimensions. Source point-center NVE
integration is used for these COM observables; no agreement of rotational
trajectories is claimed. Independent constant-force equations check COM
displacements and nonconstant velocity correlations. Twelve native ensemble
continuations restore both trajectory and reference JSON exactly.

Separate audits retain source loss of a collective displacement near
origin 2**45 and overflow of a dimensional total mass. In the first case,
an owner shift 1/128 with masses 1 and 3 moves the COM by 1/512; source
rounded COM subtraction gives zero, while native MSD is 1/262144. In the
second case, individual masses 1e308 are valid but their source sum
overflows, giving nonfinite MSD and zero VCM. Native normalized dimensional
terms retain finite centers and velocity correlations.
