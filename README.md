# MatterWeave

MatterWeave is an extensible, pure-Python molecular dynamics engine for
classical particle systems. A particle can represent an atom or a coarse-grained
bead. Combine Lennard-Jones interactions and harmonic bonds, or supply a
position-dependent potential for your model. Systems can have open boundaries
or a rectangular periodic cell.

## Run your first simulation

From the root of this repository, run the eight-particle chain for one step:

```sh
python3 -m matterweave chain --steps 1
```

```csv
step,potential,kinetic,total
0,-6.97513192054,3.52277244833,-3.45235947222
1,-6.97424850258,3.52188724815,-3.45236125442
```

Row 0 describes the initial configuration. Row 1 describes the system after one
timestep. Each energy is summed over the whole system in reduced units.
To record a longer run of the periodic 64-particle fluid:

```sh
python3 -m matterweave fluid --dt 0.002 --steps 100 > fluid.csv
```

Both examples start with seeded velocities. The default timestep is 0.002 and
the default run length is 20 steps. For use from other project directories,
install from the repository root into your active Python environment with
`python3 -m pip install .`.

## Working with the engine

- [Simulate a stretched bond](docs/first-simulation.md) and check your results against the motion of two masses connected by a spring.
- [Write a potential](docs/custom-potential.md) and check that its forces agree with the derivative of its energy.
- [Look up the public API and numerical conventions](docs/reference.md), including particle identity, periodic distances, units, and the cutoff convention.

The current engine runs serially on a CPU with Python 3.10+ and the standard
library. Practical system size depends on interaction range, density, trajectory
length, and available time and memory. Lennard-Jones interactions use an automatic choice of direct or cell-list
neighbor search. Both methods support open and periodic systems. Run the
physics tests from the repository root with `python3 -m unittest discover -s tests -v`.
