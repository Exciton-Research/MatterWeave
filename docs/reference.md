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

**LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, search="auto").** With
`u(r) = 4 * epsilon * ((sigma/r)**12 - (sigma/r)**6)`, the pair energy below
the cutoff is `u(r) - u(cutoff)`. At and beyond the cutoff, both pair energy
and force are zero. The energy is continuous at the cutoff and the force
generally jumps there. Each distinct pair is counted once, including bonded
neighbors when a bond potential is supplied in the same run.

**HarmonicBonds(bonds, stiffness, length).** Each bond is a pair of stable IDs
that must exist in the state. Each contributes `0.5 * stiffness * (r - length)**2`.
Supply each bond once. Repeated bonds, self-bonds, and nonpositive stiffness or
rest length raise a `ValueError`.

## Geometry and model limits

Stored positions remain unwrapped as particles cross boundaries. Pair distances
use the nearest periodic image on each axis. For Lennard-Jones interactions,
choose a cutoff at most half the shortest box length. For minimum-image bonds,
keep bond displacements away from the half-box ambiguity. Both built-in models
raise a `ValueError` when interacting particles coincide.

The fluid example starts on a simple cubic lattice. The chain example combines
seven springs and all-pairs Lennard-Jones interactions in open space. They are
initial-value experiments with seeded velocities and no thermostat. The automatic neighbor search
uses direct enumeration for fewer than 32 particles or periodic boxes with at most
three bins along every axis. Larger systems use spatial bins rebuilt at every force
evaluation. Select `search="all"` for the direct reference or `search="cell"` to
force binning. Both produce pairs in particle-index order. [Run the examples](../README.md)
