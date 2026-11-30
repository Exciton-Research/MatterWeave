# Springs tethering individual particle positions

`ParticleSprings` captures unwrapped primary positions by persistent ID
and applies independent harmonic tethers. It supports all seven Cartesian
direction selections, the serial and array engines, finite particles,
minimization, optional full cell work and embedded checkpoint continuation.

```python
from matterweave import ParticleSprings, evaluate

model = ParticleSprings.from_state(initial, stiffness=.4, direction='xy')
result = evaluate(current, (model,), virial=True)
print(result.energy, result.forces)
```

For each captured particle and enabled coordinate,

    displacement_i = current_position_i - reference_position_i
    energy = stiffness * sum(displacement_i**2) / 2
    force_i = -stiffness * displacement_i

There is no mass factor. Different masses therefore have different
accelerations for equal displacements. Directions are xyz (default), xy,
xz, yz, x, y or z. Disabled coordinates contribute neither energy nor
force. Finite particle shape and spin do not enter the restraint, and it
supplies no own-particle torque.

Capture selects all current owners unless particles specifies distinct
known IDs. Membership and reference coordinates remain fixed. Storage
order and current masses can change; extra owners receive zero force.
Missing captured IDs raise ValueError. Empty captures are valid. The
constructor also accepts reference_positions as explicit (ID,x,y,z) rows.
The default max_atoms=1000000 bounds capture, reference loading and input
sequences. Inner reference rows consume at most five entries before
rejecting an incorrect width.

Coordinates remain unwrapped, preserving crossings of periodic and tilted
cells. Changing the image convention halfway through a run changes the
physical displacement. Affine cell changes move current coordinates;
the reference points stay fixed in world coordinates.

## Run files and cell work

The style is particle_springs. Omit reference_positions to capture the
loaded initial State:

```json
{
  "style": "particle_springs",
  "stiffness": 0.4,
  "direction": "xz",
  "particles": [0, 2],
  "virial_mode": "position"
}
```

Both potential forms and staged protocols work. Normalized settings
replace capture arguments with explicit reference positions, which remain
in checkpoints after deleting the original input. A restart reuses them
without recapturing the later configuration. See the
[Python example](../examples/particle_springs.py) and
[runnable JSON](../examples/particle_springs.json).

```sh
python3 -m matterweave --input examples/particle_springs.json \
  --backend numpy --pressure --checkpoint saved.npz
```

Default virial_mode='none' excludes the tether from pressure, matching
source spring/self. With 'position', the virial is sum position_i outer
force_i, about the fixed world origins. Direction restrictions and
individual origins can make this tensor nonsymmetric; all nine components
are retained. Energy always contributes to native potential/extended
energy and minimization.

## Scope and source conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [spring/self manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_spring_self.rst)
- [base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_spring_self.cpp)
- [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_spring_self_kokkos.cpp)

This model implements a constant stiffness. Time/position-dependent
source equal/atom variables are not provided by this class. Stiffness
must be finite and nonnegative. Source constant K requires a positive
value; its equal-variable path accepts zero. Native zero is an explicit
inactive extension that still validates reference membership.

The source captures at fix construction, stores per-particle references
in restarts and invokes the force during minimization. Source energy
enters thermodynamics/minimization only with fix_modify energy yes;
native energy is always included. Neither source variant tallies a
position virial. The base and KOKKOS implementations square displacement
and accumulate twice the spring energy before their final division by
two. Native factored products retain finite energy when these earlier
operations underflow or overflow. Unrepresentable enabled displacements,
forces, energies or requested virial entries raise ValueError.
KOKKOS was inspected; runtime controls use the compiled base style.

The [validation archive](../benchmarks/results/particle-springs/README.md)
retains matched source snapshots/trajectories, raw decks/output, independent
100-digit checks, closed unequal-mass oscillator convergence, the known
zero-energy minimum and twelve exact ensemble continuations. Unit tests
also verify Cartesian and all nine affine derivatives for every direction,
reference bounds, inactive coordinates, finite representations, mass/order
changes and staged JSON continuation after deleting its original file.
