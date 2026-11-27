# User-supplied planar wall potentials

`TabulatedWall` (`tabulated_wall`) confines particles using a table of
distance, energy and inward-normal force. It runs natively with the
standard library, composes with bulk interactions, supports minimization
and scalar dynamics, and adds NumPy NVT/NPT, protocols and exact restart.
No LAMMPS process or external interpolation library is needed.

```python
from matterweave import TabulatedWall

wall = TabulatedWall(
    distances=(.2, .7, 1.4, 2.5),
    energies=(2.116, 1.296, .484, 0.),
    forces=(1.84, 1.44, .88, 0.),
    face="zlo", position=0.)
energy, inward_force = wall.energy_force(.9)
```

The example samples `U=.4*(r-2.5)^2`. Distances must be positive and
strictly increasing; all three arrays must have equal length, at least
two. Every energy and force must be finite. The default cutoff is the
last distance; an explicit cutoff must lie above the first and at or
below the last distance. A particle below the first distance raises an
error, without extrapolation. At or beyond the cutoff the interaction
is zero. Particles on/behind the plane are rejected.

Geometry follows [PlanarWall](planar-walls.md): six Cartesian faces,
fixed positions, `at_edge(cell,face,...)`, optional particle selection,
periodic-normal override and primary-image evaluation. `reaction_force`
returns the opposite of the summed particle forces. `virial_mode` can
be `wall` (distance traction, default), `position` (all nine coordinate
work components) or `none`. Forces act through particle centers, so
spheres and ellipsoids receive no wall torque from this interaction.

## Conservative cubic interpolation

`interpolation="hermite"` is the default. In each original distance
interval it fits one cubic energy to both endpoint energies and slopes
`U'=-force`. Its force is the exact negative derivative of that same
cubic. Energy and force are continuous at interior knots. The input
forces need not be numerical derivatives of the neighboring secants:
they specify the endpoint slopes of the interpolant. The interpolant
can overshoot; dense samples are needed to resolve a sharply varying
physical potential.

`cutoff_mode="energy_shift"` subtracts the interpolated energy at the
cutoff. `none` retains the tabulated energy and may introduce a cutoff
jump. `force_shift` additionally subtracts the cutoff tangent, giving
zero limiting energy and force there. Factored polynomial differences
preserve small shifted energies near the cutoff, including when the
cutoff is exactly a knot. Hermite uses the original grid and does not
accept `resolution`.

## LAMMPS interpolation modes

`interpolation="linear"` and `"spline"` reproduce `fix wall/table`.
First, clamped cubic splines of the original energy and force samples
are evaluated on a uniform grid of `resolution` points (default: input
sample count). Energy spline endpoint slopes are the negative endpoint
forces. Force spline slopes come from `force_derivatives=(low,high)`
or from one-sided endpoint secants. Both grids cover the full input
range, even when the interaction cutoff is inside it.

Linear mode independently interpolates uniform-grid energies and forces.
Spline mode constructs and evaluates another clamped spline for each.
These modes can have force different from the negative energy derivative
between samples. They reproduce reference trajectories; use Hermite when
the simulation requires conservative wall work. `force_shift` is accepted
only with Hermite. Both reference modes allow `none` or `energy_shift`.

The reference always computes its energy offset with **linear** lookup,
including in spline mode. Native compatibility modes retain this
convention. A spline mode cutoff inside a uniform-grid interval can
therefore have nonzero limiting energy just below the cutoff, followed
by zero at the cutoff. This is explicitly measured by the tests. The
native implementation supports two-point lookup grids safely; the
reference's final-difference preparation accesses unavailable entries
for its two-point case, so benchmark reference grids have at least nine
points. Native lower-bound checks reject every distance below the first
sample, including distances which the source's truncated integer index
can admit within its first interval.

## Table files and run input

```text
# Fixed wall table
HARMONIC
N 4 FP -0.8 -0.8

1 .2 2.116 1.84
2 .7 1.296 1.44
3 1.4 .484 .88
4 2.5 0 0
```

`TabulatedWall.from_file("wall.dat", section="HARMONIC", ...)` selects
one named section. A file can have multiple sections, comments and blank
lines. Each row contains sequential index, distance, energy and inward
force. `N` is required; optional `FP` supplies the two force derivatives.
Fortran D exponents are accepted. Invalid/incomplete or duplicate selected
sections are rejected. There is no unit conversion; file values must use
the run's chosen units. Endpoint force derivatives affect only the two
reference interpolation modes.

```json
{"style":"tabulated_wall", "file":"wall.dat", "section":"HARMONIC",
 "face":"zlo", "position":0.0, "interpolation":"hermite"}
```

File paths are relative to the run file. Inline `distances`, `energies`
and `forces` arrays are also accepted. Loading a file embeds its original
samples and settings into the native specification and checkpoint.
Restart and remaining protocol stages do not depend on the table or run
file still existing. No checkpoint layout change is needed.

## Validation and references

[Reproducible benchmark](../benchmarks/results/tabulated-walls/README.md)
compares 116 cases and 188 snapshots with unmodified LAMMPS 13 Nov 2026,
including nonuniform samples, both compatibility modes, two grid sizes,
interior/outer cutoffs, every face, selection, periodic override and
NVE/NVT/selected-axis NPT. Twelve trajectories restart exactly.

Independent checks use an 80-digit cubic energy/force oracle, near-cutoff
shift limits, nine coordinate-work derivatives and a quadratic table
whose spline and linear offset can be evaluated analytically. Refining
a Morse table approaches fourth-order energy and third-order force
accuracy. Protocol checks delete both source files before continuation.

Definitions and comparison conventions were checked against the local
manual `doc/src/fix_wall.rst` and source `src/fix_wall_table.cpp` at
revision `06428256f980b63d014d81b9ad973a6141976a1b`. The source independently
interpolates energy/force and uses a linear cutoff offset; conservative
Hermite and force-shift behavior are native additions.
[Expression walls](expression-walls.md) and [fixed region walls](region-walls.md)
provide user formulas and curved/multiface surfaces. [MovingRegion](moving-regions.md)
supplies prescribed rigid translation and rotation.
