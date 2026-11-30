# Spring on a group's radius of gyration

`GyrationSpring` restrains the mass radius of unwrapped particle centers.
It supports the serial and array engines, minimization, optional cell work,
JSON runs and exact checkpoint continuation.

```python
from matterweave import GyrationSpring, evaluate

model = GyrationSpring(stiffness=.4, target_radius=.8)
result = evaluate(state, (model,), virial=True)
captured = GyrationSpring.from_state(state, stiffness=.4, particles=(0, 2))
print(model.radius(state), result.energy, result.forces)
```

For selected centers r_i, masses m_i, total mass M and mass center C,

    Rg = sqrt(sum(m_i * |r_i-C|**2) / M)
    energy = stiffness * (Rg-target_radius)**2
    force_i = -2 * stiffness * (Rg-target_radius) * m_i * (r_i-C) / (M*Rg)

The stiffness applies to the whole group and has force/distance units.
There is no factor of one half in the energy. Finite signed stiffness and
signed target radii follow source parameter conventions. Positive
stiffness and a nonnegative target give the usual restoring restraint.
Intrinsic sphere/body size, orientation and spin do not enter Rg; the
potential supplies no own-particle torque. Coordinates are unwrapped;
no nearest-image folding is applied.

`particles=None` follows all owners in the current State. An explicit
sequence selects fixed, distinct persistent IDs; absent IDs raise
ValueError. The factory captures both the current radius and selected IDs,
so new owners receive zero force. Owner order can change and current
masses are used on every evaluation. The default max_atoms=1000000 bounds
the selected group and explicit input sequence. Empty groups have zero
radius, energy and forces. At coincident centers Rg=0, the force is zero,
following source convention; the energy is K*target_radius**2 for a
nonempty group. The energy at that point has no unique Cartesian gradient
when K*target_radius is nonzero. Zero stiffness returns zero energy and
forces after validating membership.

## Runs, energy and cell work

The style is gyration_spring. Omit target_radius, or set it to null, to
capture the loaded initial State before propagation or minimization:

```json
{
  "style": "gyration_spring",
  "stiffness": 0.4,
  "particles": [0, 2],
  "virial_mode": "position"
}
```

Both list and dictionary potential forms work. Normalized settings store
an explicit target and IDs; checkpoints and protocol stages reuse those
settings without recapturing. The original JSON file can be removed after
loading. See [the runnable input](../examples/gyration_spring.json) and
[the Python example](../examples/gyration_spring.py).

```sh
python3 -m matterweave --input examples/gyration_spring.json \
  --backend numpy --pressure --checkpoint saved.npz
```

The default virial_mode='none' excludes this restraint from pressure,
matching source spring/rg. Use 'position' for the symmetric affine work
sum (r_i-C) outer force_i. Force and virial use the same mass convention;
net force and orbital torque vanish within rounding. The restraint energy
always contributes to native potential/extended energy. This makes native
minimization available and permits consistent cell work when enabled.

## Numerical conventions and source references

The implementation uses local offsets around the highest-mass owner,
with minimum ID breaking ties. Dimensional weighted squares are summed
as mantissas and exponents before their square root. Mass fractions,
squared distances and force prefactors need not fit separately. For
example, Rg at length 1e200 can fit even though Rg**2 cannot. Finite
contributions at mass ratios spanning 600 decimal orders are preserved.
An unrepresentable final radius, displacement, energy or force raises
ValueError.

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [spring/rg manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_spring_rg.rst)
- [base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_spring_rg.cpp)
- [mass center and gyration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp)
- [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_spring_rg_kokkos.cpp)

The source subtracts the force term, supplying the restoring sign missing
from the manual's displayed force equation. Its global scalar is the
target radius, not the restraint energy. The source does not contribute
this energy to thermodynamics, tally a virial, or act during minimization.
Native energy and minimization support are explicit extensions. Source
NULL captures in the first init/run; the manual instead says at fix
specification. Native from_state captures immediately, while run-file
capture uses the loaded initial State.

Both base and KOKKOS source use raw world-coordinate mass moments and
squared distances. The base forms 2*K*(1-R0/Rg) before owner mass division;
the KOKKOS implementation divides by total mass earlier. These orders can
lose finite results. KOKKOS was inspected; the retained runtime comparisons
use the compiled base style and make no accelerator performance claim.

The [validation archive](../benchmarks/results/gyration-spring/README.md)
retains matched source forces, positions, radii and target scalars, raw
inputs/output, separate range audits, 100-digit energy/force checks,
closed oscillator convergence, a known target-radius minimum and twelve
exact ensemble continuations. Unit tests additionally check Cartesian and
all nine affine derivatives, rigid transformations, zero net force/torque,
finite representations, coincident centers, bounded input and staged
JSON continuation after deleting its source file.
