# Langevin baths with distance constraints

`Rattle` works with fixed-cell `Langevin` dynamics in both scalar and NumPy
backends. The bath applies drag and stochastic force before the corresponding
RATTLE velocity projection; the position correction includes its velocity
impulse. This projects thermostat forcing onto the permitted molecular motion.
Initial positions and velocities are projected before the first frame.

```python
from matterweave import Langevin, Rattle
from matterweave.array_md import periodic_md

frames = periodic_md(positions, velocities, box, masses=masses,
    constraints=Rattle(((0, 1, 1.),)),
    thermostat=Langevin(.5, .05, 17), dt=.001, steps=1000)
```

Temperature uses `3*N-M` degrees of freedom for `M` independent distance
constraints. Particle selection, zero net random force and absolute-step
temperature ramps retain their usual Langevin meanings. The following
constraint projection can transfer force between selected and unselected
members of a molecule. Stochastic work means no conserved extended energy is
reported. [Rotating particles and mixed systems](finite-constraints.md)
also support center-distance constraints. NPT and custom integration
remain unsupported with RATTLE.

Checkpoints preserve the absolute-step random stream, projected state and
constraint settings; continuation is exact, including from the initial frame.
`constraint_forces` and pressure retain the existing continuous holonomic
force convention. LAMMPS uses finite-step constraint impulses, so its reported
constraint forces and pressure can differ from these diagnostics.

The [benchmark](../benchmarks/constraint_langevin.py) compares zero-temperature
drag of equal/unequal-mass constrained dimers against serial LAMMPS RIGID at
revision `06428256f980b63d014d81b9ad973a6141976a1b`. Its eight trajectories
agree in positions and velocities to roundoff; the continuous exponential
drag solution is approached under timestep refinement. Source constraint
forces amplify coordinate roundoff by `1/dt^2`; the recorded force bound
explicitly accounts for this. Finite-temperature random draws differ between
engines, so a 64-dimer bath checks constraint identities and equilibrium
temperature with a conservative allowance for correlated samples instead.
[Measurements and reproduction](../benchmarks/results/constrained-langevin/README.md).

The source [SHAKE/RATTLE manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_shake.rst),
[`fix_rattle.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/RIGID/fix_rattle.cpp)
and [`fix_langevin.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_langevin.cpp)
define the force ordering and damping conventions consulted for this extension.
Fixed-distance relaxation is available through
[constrained minimization](constrained-minimization.md).
