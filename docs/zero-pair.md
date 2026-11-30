# Zero pair interaction and cutoff neighbors

ZeroPair contributes exactly zero energy, force and virial while retaining
cutoff settings for explicit neighbor observation. It implements the ordinary
source pair_style zero behavior in a native model.

```python
from matterweave import ZeroPair

model = ZeroPair(3.5, coefficients=((1,1,1.6), (2,2,2.2)),
                 mix='geometric', full=True)
rows = model.neighbors(state)
```

Force evaluation does not form geometric differences or build a neighbor
list. Coincident coordinates and finite coordinates whose differences would
overflow remain valid for this zero interaction. Other models retain their
own geometry requirements. Adding ZeroPair to a force sum does not remove
other interactions.

## Type cutoffs and neighbors

cutoff is a positive finite global distance. coefficients contains rows
(first_type,second_type[,cutoff]). The optional row cutoff defaults to the
global value. Reversed type pairs identify the same entry and duplicates
are rejected. Unspecified diagonal cutoffs use the global value; unspecified
unlike entries mix their two diagonal cutoffs. Explicit unlike entries win.
Supported mix choices are geometric, arithmetic and sixthpower:

    geometric:  sqrt(a*b)
    arithmetic: (a+b)/2
    sixthpower: ((a**6+b**6)/2)**(1/6)

Dimensional products and sums combine before conversion to floating point.
Scaled roots retain finite answers when intermediate products or powers
would overflow or underflow. Equal diagonal values retain their exact stored
value. Native supplies global defaults for undeclared type pairs; source
scripts still require pair_coeff declarations for their types.

cutoff_for(first_type,second_type) returns the resolved cutoff. neighbors(state)
returns an immutable tuple of ZeroPairNeighbor records with first and second
particle IDs, displacement x_first-x_second, distance, resolved cutoff, and
separate lj_weight and coul_weight values. ID values follow the input State;
they need not be consecutive. State row order determines half-list order.
The geometric condition is strictly distance < cutoff, including coincident
owners when their distinct IDs are within range.

full=False returns each physical pair once. full=True returns both directions
adjacently, reversing IDs and displacement. It does not double physical
energy or forces. The observation is separate from force evaluation and does
not change an integrator, coordinates, velocities or cached forces.

A SpecialBonds graph supplies both weight channels. A neighbor is omitted
only if both weights are zero. A zero LJ weight and nonzero Coulomb weight
therefore retain the row, even though ZeroPair applies no Coulomb force.
Half-weighted rows retain their geometric distance and report their weights.
A top-level run-file special_bonds setting attaches the same graph as for
other registered pair potentials, including zero-force bonds.

Periodic observations use the existing native minimum-image convention and
require the search radius to fit within half the shortest periodic face
height. Large cutoffs that enumerate multiple periodic images are outside
this observer's scope. Force evaluation itself does not need this geometric
restriction. search selects auto, all or cell candidate enumeration. Distances
use scaled hypot rather than squared cutoffs, retaining tiny and large
finite open-system distances. max_atoms and max_pairs default to one million;
the latter counts returned rows, including both directions of a full list.

## Input, imports and continuation

```json
{"style": "zero_pair", "cutoff": 3.5,
 "coefficients": [[1,1,1.6],[2,2,2.2]],
 "mix": "geometric", "full": true}
```

A LAMMPS data-file system can instead use lammps_coefficients='zero' to import
Pair Coeffs or PairIJ Coeffs. Type-only rows use the supplied global cutoff;
a single value overrides it. lammps_coefficients='zero/nocoeff' discards all
fields after the type identifiers and uses the global cutoff. Arbitrary
nonnumeric ignored fields are accepted in this explicit mode. The general
reader retains type-only pair coefficient records; conversion to a force
style that requires values still rejects incomplete rows.

```json
{"style": "zero_pair", "cutoff": 3.5, "full": true,
 "lammps_coefficients": "zero/nocoeff"}
```

All cutoffs, mixing, full-list selection, limits and exclusions are embedded
in native checkpoints. Imported files can be deleted after constructing the
run. Both scalar and NumPy force evaluation, minimization and fixed-cell
protocols support the model. Source binary restart files are not imported.
The example [input](../examples/zero_pair.json) and
[configuration/neighbor runner](../examples/zero_pair.py) demonstrate retained
zero-force bonds and their nonbonded exclusion graph.

This model represents ordinary zero pair interactions. Use the separate
[ReciprocalEwald or ReciprocalPPPM contribution](reciprocal-only.md) to model
source zero/coul electrostatics. Native Ewald and PPPM models retain their
documented complete-energy meaning.
Distributed ghost exchange, source neighbor skin storage and source rRESPA
list management are not represented by this snapshot observer.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[pair_style zero manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_zero.rst),
[pair_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zero.cpp), and the distance mixing rules in
[pair.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair.cpp). Actual source neighbor observations use
[compute pair/local](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_pair_local.rst),
[compute_pair_local.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_pair_local.cpp) and
[compute property/local](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_property_local.rst).

The [benchmark](../benchmarks/zero_pair.py) and
[raw results](../benchmarks/results/zero-pair/results.json) include 72 matched
source controls (144 frames). They cross two cells, three mixing rules,
uniform/type-specific cutoffs, half/full settings and three exclusion modes.
All observed physical pair IDs match exactly; geometric differences are at
most 1.777e-15. The source pair/local compute requests its own half list even
when pair_style zero requests a full list. Native full output is checked as
both directions of those same observed physical source pairs, not as a
claim that source pair/local itself emits both directions.

Twenty-seven independent 100-digit mixing controls span ordinary, tiny and
large dimensional cutoffs. Six independent 100-digit dense-geometry controls
verify the exact type-dependent pair graph in half/full modes. Four further
controls check strict boundaries, coincident owners and tiny/large distances
whose squared values would lose range. Four deleted-input imports cover both
coefficient sections and ordinary/nocoeff modes. All 76 complete native
physical checkpoint continuations are exact; focused tests additionally
verify retained observer behavior and embedded multi-stage continuation.
