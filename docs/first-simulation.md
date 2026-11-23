# Simulate a stretched bond

Two unit masses start at rest, 1.2 length units apart. A spring with rest
length 1 and stiffness 2 pulls them together. This example follows their
separation and total energy for one reduced time unit. Run the code in a Python
session from the repository root or with MatterWeave installed.

```python
from math import cos
from matterweave import HarmonicBonds, State, evaluate, velocity_verlet

initial = State(
    ids=(10, 20),
    masses=(1.0, 1.0),
    positions=((0.0, 0.0, 0.0), (1.2, 0.0, 0.0)),
    velocities=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
)
spring = HarmonicBonds(bonds=((10, 20),), stiffness=2.0, length=1.0)
terms = [spring]

forces = evaluate(initial, terms).forces
assert forces[0][0] > 0 and forces[1][0] < 0

dt = 0.01
for state, result in velocity_verlet(initial, terms, dt=dt, steps=100):
    if state.step % 25 == 0:
        separation = state.displacement(1, 0)[0]
        total = result.energy + state.kinetic_energy
        print(f"{state.step:3d}  {separation:.5f}  {total:.6f}")

expected = 1.0 + 0.2 * cos(2.0 * state.step * dt)
assert abs(separation - expected) < 1e-5
```

The first row should give separation 1.20000 and total energy 0.040000. The
bond uses particle IDs 10 and 20. The call to `displacement(1, 0)` uses their
storage indices and returns the vector from the first particle to the second.
Here its x component equals the separation because motion stays on the x axis
and the particles keep their order.

The relative coordinate oscillates with angular frequency
`sqrt(k * (1/m1 + 1/m2)) = 2`. At time 1 the separation should be about
0.91677. To check convergence, halve `dt` and double `steps` so the physical
duration stays fixed. Compare the final position error with the analytical
solution at both timesteps.

To follow a different observable, compute it inside the loop. Each iteration
yields a complete state, so measurements can be streamed to disk even for a
long trajectory. [Public API and units](reference.md)
