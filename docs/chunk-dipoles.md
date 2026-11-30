# Chunk charge and permanent dipole moments

`chunk_dipoles` measures charged and polar chunks with the standard library.
It returns each chunk's label, selected owner IDs, atomic correction center,
net charge, laboratory moment and magnitude. It does not evaluate forces or
change charges or state.

```python
from matterweave import chunk_dipoles

labels = (1, 1, 2, 2)
result = chunk_dipoles(state, labels, chunks=(1, 2, 3))
for chunk in result.chunks:
    print(chunk.label, chunk.charge, chunk.vector, chunk.magnitude)

polar = chunk_dipoles(state, labels, dipoles=laboratory_moments)
water = chunk_dipoles(state, labels, charge_sites=tip4p_model)
```

Assignment, groups, label zero and explicit empty rows follow
[chunk kinetic analysis](chunk-kinetics.md). Labels cover all primary owners;
`ids` selects contributing owners. Default output includes all positive
labels in the snapshot, including labels populated only outside the group.
Explicit `chunks` preserves the requested order and can add empty rows.
Empty chunks have zero center, charge, vector and magnitude. Default
max_atoms=1000000 and max_chunks=1000000 bound the selection and output.
Moment fields are resolved once and owners partitioned once, so many chunks
do not require repeated full-state scans.

For each selected chunk the definition is

    Q = sum(q_i)
    M = sum(q_i * (charge_position_i - C) + permanent_moment_i)

C is the mass-weighted center of the original atomic positions by default;
`center='geometry'` selects their arithmetic mean. Coordinates are unwrapped
State positions. Atomic charge sums do not use nearest-image folding.
Changing the center changes a charged chunk's moment by minus Q times
the center change. No division by owner count or volume applies. Magnitudes
have units charge times distance, including permanent contributions.

`dipoles` supplies one finite laboratory vector per primary owner.
Alternatively `body_dipoles` supplies (type,mux,muy,muz) rows, transformed
using the State's finite-body quaternions. The arguments are exclusive and
follow [group dipole measurement](dipole-analysis.md). Permanent moments
are explicit inputs and are not inferred from a potential. Point entries
in a mixed body state require zero body moments.

`charge_sites` accepts `TIP4PCharges`. Its water IDs and equilibrium geometry
move each oxygen charge to the implicit M site while leaving its atomic
mass and permanent moment at oxygen. Both hydrogens may belong to other
chunks or lie outside the selected group. The original full snapshot still
defines their nearest-image displacements. The correction center uses the
selected atomic positions, including when only oxygens are selected.

## Numerical conventions and source validation

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_dipole_chunk.rst),
[generic implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_dipole_chunk.cpp)
and [TIP4P implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_dipole_tip4p_chunk.cpp).
No separate accelerator variants are present in the pinned source.
The source four columns are Mx, My, Mz and magnitude; native entries also
retain IDs, centers and charge.

Mass centers use a highest-mass owner anchor, breaking ties by lowest ID;
geometric centers use the lowest ID. Dimensional weighted terms avoid
discarding a tiny mass paired with a large lever arm. Subnormal weighted
terms use exact binary fractions before rounding. The dimensional total
mass need not fit in a float. Charge contributions are accumulated relative
to the local center, and magnitude uses hypot. Nonrepresentable requested
results raise ValueError; finite results still have ordinary rounding limits.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_dipoles --lmp /path/to/lmp \
  --out benchmarks/results/chunk-dipoles
python3 examples/chunk_dipoles.py --center geometry
```

The [benchmark](../benchmarks/chunk_dipoles.py) retains raw decks, data,
screens and [results](../benchmarks/results/chunk-dipoles/results.json).
Its 673 controls compare chunk charge, all four source columns and the
corresponding global dipole, across 1346 static frames. Cases include finite
representations, body/laboratory moments, both centers, groups, gaps, empty
chunks, two dimensions, tilted/unwrapped cells and split TIP4P waters.
Source snapshots of body moments validate their current laboratory values;
they do not establish agreement of rotational trajectories.

A matched range case has masses 1e-300 and 1e300, a light owner at x=1e300
and charge 1e300 on the heavy owner at zero. Both chunk and group moments
are exactly -1 along x; prematurely normalizing the light mass would lose
this contribution. Separate audits retain source squared-norm loss at
component scales 1e-200 and 1e200, and a 0.00260417 component error after
common translation by 2**45. Native agrees with the latter's 100-digit
stored-coordinate moment within 5.56e-17. Independent literal moments,
implicit-site geometry and reciprocal charge/length checks supplement
source agreement. Twelve point/sphere/body ensemble continuations reproduce
all observed chunk fields exactly after restart.
