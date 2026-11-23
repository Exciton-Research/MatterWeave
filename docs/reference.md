# Public API and numerical conventions

All names below are available directly from `matterweave`.

| API | Meaning |
| --- | --- |
| `State(ids, masses, positions, velocities, cell=None, step=0)` | Immutable snapshot. Supply one unique integer ID, positive finite mass, Cartesian position, and Cartesian velocity per particle. Each vector has three finite components. |
| `Cell(lengths)` | Rectangular periodic box with three positive side lengths. Supply it to `State` to enable periodicity on all three axes. The default cell value gives open boundaries. |
| `state.displacement(i, j)` | Position at storage index `i` minus position at index `j`, with the minimum image applied when a cell is present. `cell.minimum_image(delta)` applies the same operation to a displacement vector. |
| `state.kinetic_energy` | Total kinetic energy, the sum of one half mass times speed squared. |
| `Potential` | Protocol for a position-dependent term implementing `evaluate(state)`. Custom terms can satisfy it directly. |
| `Evaluation(energy, forces)` | Total potential energy and one Cartesian force per particle in storage order. |
| `neighbor_pairs(state, cutoff, method="auto")` | Iterate over distinct pairs strictly within the cutoff. Each record contains two storage indices, their minimum-image displacement (open-space displacement for an open system), and squared distance. |
| `VerletList(cutoff, skin, method="auto")` | Keep the instance across frames and iterate over `pairs(state)` for current neighbors in the same format as `neighbor_pairs`. |
| `evaluate(state, potentials)` | Evaluate and sum a sequence of terms at fixed positions. An empty sequence yields zero energy and forces. |
| `velocity_verlet(state, potentials, dt, steps)` | Iterate over `(state, evaluation)` pairs. A positive finite timestep and a nonnegative integer step count yield the input snapshot and then one snapshot per completed step. |

## Units and timestep

Choose a reference length, mass, and energy and express all inputs in that
system. The corresponding unit of time is length times the square root of
mass divided by energy. For example, choosing length sigma, mass m and energy
epsilon gives a time unit of `sigma * sqrt(m / epsilon)`. Distances in a cell,
bond lengths, and cutoffs all share the same length unit.

Velocity Verlet applies a half kick, advances positions, evaluates the new
forces, then completes the velocity update. The yielded kinetic and potential
energies refer to the same completed step. Test timestep sensitivity at a fixed
physical duration. The shortest or stiffest motions can set the required step
size. [Worked convergence example](first-simulation.md)

## Built-in interactions

**LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, search="auto", skin=0.0).** With
`u(r) = 4 * epsilon * ((sigma/r)**12 - (sigma/r)**6)`, the pair energy below
the cutoff is `u(r) - u(cutoff)`. At and beyond the cutoff, both pair energy
and force are zero. The energy is continuous at the cutoff and the force
generally jumps there. Each distinct pair is counted once, including bonded
neighbors when a bond potential is supplied in the same run.

**HarmonicBonds(bonds, stiffness, length).** Each bond is a pair of stable IDs
that must exist in the state. Each contributes `0.5 * stiffness * (r - length)**2`.
Supply each bond once. Repeated bonds, self-bonds, and nonpositive stiffness or
rest length raise a `ValueError`.

### Harmonic bond angles

`HarmonicAngles(angles, stiffness, theta0)` adds
`0.5 * stiffness * (theta - theta0)**2` per triplet. The middle particle is
the vertex. The two vectors point from the vertex to the outer particles,
so a straight chain has `theta = pi`. Supply the equilibrium angle in
radians from zero through pi and the positive stiffness in energy per
radian squared. Each triplet has three distinct IDs. Reversing the outer
IDs describes the same angle. Specify each angle once and list its bonds
separately if the arm lengths should also resist stretching.

```python
from math import radians
from matterweave import HarmonicAngles, HarmonicBonds, State, velocity_verlet

state = State(ids=(10, 20, 30), masses=(1., 1., 1.),
              positions=((1., 0., 0.), (0., 0., 0.), (0., 1., 0.)),
              velocities=((0., 0., 0.),) * 3)
bonds = HarmonicBonds(((10, 20), (20, 30)), stiffness=30., length=1.)
bend = HarmonicAngles(((10, 20, 30),), stiffness=8., theta0=radians(110))
for frame, result in velocity_verlet(state, [bonds, bend], dt=0.002, steps=100):
    if frame.step % 10 == 0:
        print(frame.step, result.energy, bend.evaluate(frame).energy)
```

Here the angle starts at 90 degrees and the initial bending energy is about
0.4874. The reference engine uses stable particle IDs and supports open or
periodic boundaries. The NumPy integrator accepts `angles=` with zero-based
particle rows. In a periodic cell, each arm uses its own minimum image.
A zero-length arm raises `ValueError`. An exactly collinear geometry has
zero bending force at its equilibrium angle. Away from equilibrium it raises
`ValueError` because the bending plane is undefined. Give a chain with a
bent equilibrium angle a noncollinear starting geometry.

### Proper dihedrals

`FourierDihedrals(dihedrals, terms)` acts on ordered quartets `(i, j, k, l)`.
The twist `phi` is the right-handed rotation about the axis from j to k,
from the projected j-to-i arm to the projected k-to-l arm. Both arms are
projected onto the plane perpendicular to the axis. When they point the same
way, phi is zero (cis). Reversing all four IDs gives the same torsion.
Consecutive bond vectors use the minimum image in a periodic box.

Each term `(K, n, phase)` contributes `K * (1 + cos(n*phi - phase))` per
quartet, with signed amplitude K in energy units, nonnegative integer
multiplicity n and phase in radians. A zero multiplicity gives a constant
energy. A nonconstant torsion raises `ValueError` when a bond has zero length
or three consecutive particles are exactly collinear.

```python
from math import radians
from matterweave import FourierDihedrals

twist = FourierDihedrals(((0, 1, 2, 3),), ((1.2, 3, radians(30)),))
```

This term has minima at 70, 190 and 310 degrees. Supply the object in the
potential list to `velocity_verlet` using particle IDs, or as
`dihedrals=twist` to `periodic_lj` using zero-based row indices. Bonds,
angles and pair forces are specified separately and add to the total energy.
[LAMMPS conventions, numerical checks and timing](torsion-benchmark.md)

## Geometry and model limits

Stored positions remain unwrapped as particles cross boundaries. Pair distances
use the nearest periodic image on each axis. For Lennard-Jones interactions,
choose a cutoff at most half the shortest box length. For minimum-image bonds,
keep bond displacements away from the half-box ambiguity. The pair and bond models
raise a `ValueError` when interacting particles coincide.

The fluid example starts on a simple cubic lattice. The chain example combines
seven springs and all-pairs Lennard-Jones interactions in open space. They are
initial-value experiments with seeded velocities and no thermostat. The automatic neighbor search
uses direct enumeration for fewer than 32 particles or periodic boxes with at most
three bins along every axis. Other systems use spatial bins during a search. Select `search="all"` for the direct reference or `search="cell"` to
force binning. Both produce pairs in particle-index order. [Run the examples](../README.md)

## Reusing neighbors during dynamics

Pass `LennardJones(skin=0.3)` in the potential list to keep candidate pairs across
timesteps, as in the fluid example. Skin is a distance in the same units as
the cutoff. At a rebuild the engine stores pairs inside cutoff plus skin.
Each force evaluation uses current separations and the original physical cutoff.
The half-box restriction applies to the physical cutoff.

The list rebuilds when any unwrapped position moves more than half the skin
from its build position, the periodic box changes, or particle IDs or their
order change. A larger skin can save rebuilds while increasing the number of
candidate pairs checked each step. Choose the value by timing a representative
trajectory. The default `skin=0.0` performs a fresh search each evaluation.
