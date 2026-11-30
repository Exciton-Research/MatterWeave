# Projected complex bond order

`hexatic_order` calculates local complex bond order for hexagonal and
other planar symmetries. It selects neighbors by their full 3D distances
and measures their angles in the xy plane, following source
hexorder/atom. The calculation works without NumPy and requires no force
field.

```python
from matterweave import hexatic_order

result = hexatic_order(state, 1.1, degree=6, neighbors=6)
print(result.values, result.magnitudes)
```

The [executable example](../examples/hexatic.py) analyzes a perfect
triangular crystal, or the coordinates in a native JSON run input:

```sh
python3 examples/hexatic.py --out hexatic.json
python3 examples/hexatic.py --input examples/nm.json --cutoff 2.8 \
  --neighbors all --out hexatic-cluster.json
```

## Definition, phase and neighbor selection

For each selected center i, choose N nearest neighbors strictly inside
cutoff and average the unit complex bond phases:

```text
q_n(i) = average_j exp(i*n*theta_ij)
theta_ij = atan2(y_i-y_j, x_i-x_j)
```

The center-minus-neighbor direction matches the source. Reversing it
changes the sign for odd n. A uniform rotation by phi multiplies each
q_n by exp(i*n*phi), while its magnitude stays unchanged. A perfect
triangular lattice with n=6 and six nearest neighbors has |q_6|=1. A
square lattice with n=4 and four nearest neighbors likewise has |q_4|=1.
These local values retain their complex phase; no global average is
inferred.

Defaults are degree=6 and neighbors=6. Degree is a nonnegative 32-bit
integer. Neighbors is nonnegative or None; zero and None both use all
cutoff neighbors, matching the source's zero/NULL settings. Empty or
insufficient neighborhoods return zero. `ids` selects centers by distinct
known particle IDs; unselected centers return zero. All nonexcluded
neighbors participate, regardless of their membership in ids.

`HexaticOrder` exposes primary `ids`, `degree`, complex `values`,
`neighbor_counts`, real/imaginary `rows` and `magnitudes`. Counts give the
selected population for valid neighborhoods and the available population
for insufficient ones. The magnitude is bounded by one mathematically,
with ordinary floating-point roundoff in the returned values.

## Projected directions and stable evaluation

A selected bond with nonzero degree must have a nonzero xy projection.
A vertical 3D bond or coincident selected pair otherwise has an undefined
planar angle, so native raises a clear error. Degree zero is the constant
phase one and remains well-defined for such neighbors. Unselected and
insufficient neighborhoods do not evaluate unused directions.

Native uses Cartesian hypot to normalize projected vectors, followed by
integer squaring of their unit complex phase. Intermediate normalization
controls amplitude drift. This also preserves exact Cartesian phases for
large integer powers, including odd powers of -1. Ordinary neighbor
searches use direct norms when squared cutoff arithmetic is subnormal,
underflows or overflows. Uniformly changing length units leaves the
result unchanged; native checks include scales 1e-200 through 1e200.

## Periodic cells, exclusions and limits

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
[snapshot structure analysis](structure.md). Default nearest images obey
the half-cell cutoff rule. `images=True` supplies complete periodic
neighbors, including self copies. Projected order in a one-site square
cell or two-site triangular cell then matches its supercell.

Molecular pairs excluded in both LJ and Coulomb channels are omitted.
Any nonzero factor retains a whole neighbor. Explicit image exclusions
use ImageSpecialBonds. Source neighbor-list conventions can depend on the
active force style; matched controls use pair_style zero with explicit
weights. The default image and accepted-half-pair limits are 100000 and
1000000, respectively. Invalid parameters, groups and resource settings
fail clearly.

For planar systems, suppress z periodicity in the native state. LAMMPS
requires a periodic z boundary in its 2D input and suppresses that
direction with its separate dimension setting. Matched controls use these
corresponding representations. In 3D, vertical image bonds inside cutoff
have the same undefined xy direction as any other vertical bond.

## Source references and validation

References are the [hexatic manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_hexorder_atom.rst),
[base source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_hexorder_atom.cpp),
[OPENMP source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/compute_hexorder_atom_omp.cpp) and
[KOKKOS source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/compute_hexorder_atom_kokkos.cpp).
The reference executable enables EXTRA-COMPUTE. No parent source was
changed.

The source CPU implementation normalizes with 1/sqrt(dx^2+dy^2) and
raises a complex number to an integer power. A zero projection produces
nonfinite components at nonzero degree. A separate audit preserves that
output and native's explicit undefined-direction error. OPENMP uses the
same helper. KOKKOS evaluates a trig form with atan2; it can select a
finite angle for a zero projection instead. Undefined projected
orientations are excluded from matched-value claims.

The [reproducible archive](../benchmarks/results/hexatic/README.md)
compares real and imaginary components for grouped/typed 2D/3D clusters,
triclinic cells, nearest/all neighbor choices, molecular factors and
primitive/supercell lattices. Two static frames per source control check
repeated invocation. Independent angle sums, exact planar-lattice
magnitudes, rotation phases and length-unit covariance verify the native
calculation separately. Point/sphere/asphere NVE/NVT/NPT/Langevin controls
recompute the complete complex values identically after exact restart.

The archive contains 250 matched controls, 500 static source frames,
146 independent checks, one undefined-projection audit and twelve exact
continuations. Maximum source component error is 2.887e-15; maximum
independent complex error is 3.666e-15.
