# MatterWeave

A small, independent particle dynamics package written in Python 3.10+.
The runtime uses only the standard library. From the project directory run:

    python -m matterweave fluid --steps 20
    python -m matterweave chain --steps 100
    python -m unittest discover -s tests -v

With pip available, install using `python -m pip install .`. Each example
prints step, potential energy, kinetic energy and total energy as CSV.

## Model and interface

Use consistent reduced units throughout. State contains stable integer IDs,
masses, unwrapped Cartesian positions and velocities, and an optional
orthorhombic periodic cell. For each potential, implement
`evaluate(state) -> Evaluation`, returning the total potential energy and
Cartesian forces in particle storage order. Pass any sequence of conservative
position-dependent terms to `velocity_verlet(state, potentials, dt, steps)`.
The iterator yields the initial state and every completed step with its force
evaluation. Compute observables from those snapshots.

The fluid example starts 64 particles on a lattice. The open eight-particle
chain combines harmonic bonds and Lennard-Jones interactions between all
pairs, including bonded neighbors. The cutoff shifts the potential energy
continuously to zero; the force jumps at the cutoff. The examples use
deterministic initial velocities and constant-energy dynamics.

This is a serial small-system reference implementation. Pair enumeration
takes quadratic time. Tuples and immutable snapshots prioritize inspectability.
