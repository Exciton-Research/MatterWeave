# Write and verify a potential

A potential is a Python object with an `evaluate(state)` method. As an example,
confine one particle to an isotropic harmonic trap centered on the origin. Its
energy is half the stiffness times the squared distance from the origin. Its
force points back toward the origin.

```python
from dataclasses import dataclass, replace
from math import isclose
from matterweave import Evaluation, State, evaluate, velocity_verlet

@dataclass(frozen=True)
class Trap:
    stiffness: float

    def evaluate(self, state: State) -> Evaluation:
        k = self.stiffness
        energy = 0.5 * k * sum(x*x for row in state.positions for x in row)
        forces = tuple(tuple(-k*x for x in row) for row in state.positions)
        return Evaluation(energy=energy, forces=forces)

state = State(
    ids=(7,), masses=(1.0,),
    positions=((0.5, 0.0, 0.0),), velocities=((0.0, 0.0, 0.0),),
)
trap = Trap(stiffness=4.0)
result = evaluate(state, [trap])
assert result.energy == 0.5
assert result.forces == ((-2.0, 0.0, 0.0),)

def energy_at(x):
    displaced = replace(state, positions=((x, 0.0, 0.0),))
    return evaluate(displaced, [trap]).energy

h = 1e-6
gradient = (energy_at(0.5 + h) - energy_at(0.5 - h)) / (2*h)
assert isclose(result.forces[0][0], -gradient, rel_tol=1e-8)

for snapshot, evaluation in velocity_verlet(state, [trap], dt=0.01, steps=50):
    pass
assert snapshot.positions[0][0] < state.positions[0][0]
```

Return one finite Cartesian force vector per particle, in the same order as
`state.positions`, and a finite total potential energy. Keep the calculation
position-dependent for this integrator. Supply multiple terms in the same list
to add their forces and energies. Any pair exclusions belong in the term that
evaluates those pairs.

The trap intentionally uses unwrapped coordinates and a fixed origin. For a
periodic pair interaction, use `state.displacement(i, j)` and add equal and
opposite forces to the two particle rows. Check the energy gradient at a smooth
point away from the cutoff and periodic image boundaries. [Numerical conventions](reference.md)
