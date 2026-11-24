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

## Vectorized forces in a periodic system

`periodic_md` accepts named Python functions for position-dependent forces.
Each function receives read-only float64 arrays of unwrapped positions
(N by 3) and box lengths (3). Return the total potential energy and the
negative gradient with respect to every particle position. You can capture
particle groups, species, and coefficients in the function. Apply the
minimum-image convention yourself for terms that depend on periodic distances.

This collective harmonic restraint pulls every particle toward the group's
instantaneous geometric center. It has zero net force. With unit masses and
unit stiffness, the displacement from the center oscillates at unit angular
frequency.

```python
import numpy as np
from matterweave.array_md import periodic_md

def restraint(x, box):
    displacement = x - x.mean(axis=0)
    return 0.5 * np.sum(displacement**2), -displacement

x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
terms = {"collective-restraint-k1": restraint}
for frame in periodic_md(x, np.zeros_like(x), (8.,)*3, dt=.005, steps=200,
                         extra_potentials=terms):
    pass
expected = x.mean(axis=0) + (x - x.mean(axis=0)) * np.cos(1.)
np.testing.assert_allclose(frame.positions, expected, atol=1e-6, rtol=0.)
```

Add `bonds=`, `angles=`, `dihedrals=`, or a built-in pair `model=` to the
same run. Each term contributes once to the total. With no terms, particles
move freely. Use a stable name identifying each custom force and its
parameters. NumPy checkpoints record these names. Supply the same functions
and parameter values on restart via `restart(path, steps=100,
extra_potentials=terms)`. The checkpoint cannot verify changes inside Python
functions. These callbacks run through the single-node Python API.

### Reporting a custom virial

For pressure measurements, return the term's extensive virial in
`xx, yy, zz, xy, xz, yz` order. In serial code supply
`Evaluation(energy, forces, virial)`. To compute the virial only when
requested, implement `evaluate_with_virial(state)` as well as
`evaluate(state)`. A NumPy callback can return `(energy, forces, virial)`.
Both engines require an explicit virial for every custom contribution when
measuring pressure. Include any explicit cell dependence of the energy.
[Pressure definition](reference.md#pressure-and-stress)
