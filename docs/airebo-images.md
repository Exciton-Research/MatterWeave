# Adaptive hydrocarbon primitive cells

`AIREBOImages` / `airebo_images` evaluates periodic image graphs for
[`AIREBO`, `AIREBOMorse` and `AIREBOBC`](airebo.md). It includes their
reactive bond energy, screened LJ/Morse terms, explicit torsions and
bond-centric coordination fit, according to the selected parent flags.
The cutoff may span multiple cells. Energy and cell work belong to one
primary cell; image forces accumulate onto their physical owners.

```python
from matterweave import AIREBO, AIREBOImages

potential = AIREBOImages(AIREBO.from_file("CH.airebo"))
```

```json
{"style":"airebo_images", "model":{
  "style":"airebo_morse", "file":"CH.airebo-m",
  "cutoff_scale":3.0, "lj":true, "torsion":true}}
```

Runnable examples use the parent checkout's coefficient files:
[AIREBO](../examples/airebo-images.json),
[AIREBO-M](../examples/airebo-morse-images.json) and
[AIREBO-BC](../examples/airebo-bc-images.json). Their primitive one-carbon
cells have self-image attraction and stress while translation force is
exactly zero. Each fit retains its own coefficients and spline tables.

## Chemical contexts and screened images

The graph retains each `(physical owner, lattice translation)` as a
separate vertex. As in [REBOImages](rebo-images.md), three chemical hops
provide complete coordination, conjugation and dihedral contexts. With
intermolecular interactions enabled, every image inside its actual
type-pair cutoff is added as an endpoint, together with its complete
three-hop chemical environment. This conservative closure covers the
virtual-bond order needed by the inner LJ/Morse switch as well as all
one-, two- and three-bond connectivity paths.

Screening paths must reach the particular image endpoint of the radial
pair. Reaching a different image of that physical owner does not screen
the pair. Fully connected pairs are omitted. Partial path products
retain their analytic derivatives. At tied maxima of distinct paths,
the parent maximum-product law remains nondifferentiable; neighbor order
chooses the first maximum. Smooth force comparisons avoid these ties.

A chemical or long-range bond between primary vertices counts once;
a bond from a primary vertex to a translated endpoint counts one half.
The matching directed image supplies the other half. Torsions use the
same weighting of their central C-C bond. Halo-only bonds contribute
coordination context without independent energy. Distinct images remain
distinct in torsion exclusions and bond-order environments.

Long pairs without a connectivity derivative use the parent's analytic
radial force. Coupled pairs use its reverse differentiation graph. Both
paths apply image weights before accumulating force and virial. Direct
radial self-image forces are canceled on their owner immediately; their
stress is retained. This also avoids numerical translation-force residue
in a one-owner cell. Long-pair candidates need at least one primary
endpoint, avoiding a separate long-range energy calculation between
temporary halo vertices.

## Geometry, limits and serialized runs

Open, orthogonal, restricted triclinic and independently periodic axes
are supported. NULL/None mappings are excluded before enumeration,
including overlapping ignored particles. Included overlaps are errors.
Fixed molecular exclusions do not replace reactive path screening.

`max_images=100000` limits candidate translations per physical pair and
`max_sites=100000` limits primary plus temporary image vertices. Both
must be positive integers. Increasing the bounds allows more work; the
explicit graph is intended as a single-process reference implementation.
With intermolecular terms enabled, a conservative graph reach is the
parent radial cutoff plus three chemical cutoffs. Without them, it is
three chemical cutoffs. Cells whose periodic face heights are at least
twice this reach, and open systems, forward to the ordinary parent model.

The nested parent must be exactly `AIREBO`, `AIREBOMorse` or `AIREBOBC`.
Separate `REBO` fits use `REBOImages`. Nested file paths resolve relative
to the JSON run file. Specifications and checkpoints embed coefficients,
chemical mappings, cutoff/energy flags, BC knots and graph limits.
Original JSON and potential files may be deleted before continuation.

Scalar evaluation requires only the standard library. NumPy runs support
NVE/NVT/NPT, Langevin baths, sphere spins and oriented bodies, with exact
continuation. Image construction normalizes coordinates and cell entries
to ordinary floats, so NumPy cell tilts and JSON-reloaded cell tilts
produce identical arithmetic, including midpoint pressure measurements.
The original large-cell parent path retains its arithmetic.

Units follow the parent CH fits: eV and Angstrom; ps dynamics need masses
in eV ps^2/Angstrom^2. Native bath temperature is energy. The source
benchmark explicitly converts amu, kelvin and bar using the pinned
metal-unit table. Source and native runs both specify the radial switching
start and endpoint for nondefault cutoffs.

## Validation and source references

The [benchmark](../benchmarks/airebo_images.py) records 108 source controls,
360 source frames and 57 exact continuations. All three model families
and all four LJ/torsion flag combinations are exercised. Cases include
buckled graphene, displaced bilayers, partial connectivity paths, inner
virtual-bond switches, mixed C/H chains, fractional self-image chains,
triclinic diamond and overlapping NULL mappings. Explicit supercells
independently check image multiplicities; standard and nondefault cutoffs
are compared directly. Source NVE/NVT/triclinic NPT and native rotational
baths continue exactly.

Maximum source force, energy and native pressure differences are
`4.34e-13`, `3.27e-13` and `1.01e-14`. Eighteen independent LJ/Morse
lattice sums, including their full cell work and cutoff endpoints, agree
within `1.74e-18`. NVE refinement ratios range from `4.0000057` to
`4.0000364`. Tests also check all Cartesian/nine affine derivatives,
winding, permutation, ignored overlaps, limits, preserved parent terms,
all particle/bath geometries and deleted-file staged protocols.
[Recorded results and portable source decks](../benchmarks/results/airebo-images/README.md).

Consulted the [AIREBO manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_airebo.rst),
[`PairAIREBO`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_airebo.cpp),
[`PairAIREBOMorse`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_airebo_morse.cpp)
and [`PairAIREBOBC`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_airebo_bc.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The source `init_one` describes chemical/virtual-bond ghost reaches;
`FLJ`, `FREBO` and `TORSION` specify connectivity and bond counting.
Native local Hermite spline arithmetic follows the parent conventions.
No LAMMPS source is changed.
