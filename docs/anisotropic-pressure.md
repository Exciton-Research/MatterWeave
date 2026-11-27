# Independent-axis NPT dynamics

`AnisotropicNPT` controls the three orthorhombic lengths independently
under a common external scalar pressure. Each responds to its diagonal
pressure component. It implements LAMMPS `fix npt aniso` with `couple none`,
MTK corrections, thermostat chains and optional target ramps.

Use [AxisNPT](axis-pressure.md) to select lengths, couple their fractional
changes or leave inactive directions nonperiodic. Its partial-axis MTK
work convention and reference differences are documented separately.

```python
from matterweave import AnisotropicNPT
from matterweave.array_md import periodic_md

ensemble = AnisotropicNPT(temperature=1.0, pressure=0.1, tdamp=0.2, pdamp=1.0,
                         tchain=3, pchain=3)
frames = periodic_md(positions, velocities, box, npt=ensemble, steps=1000)
```

In run files, select the mode inside `npt`:

```json
"npt": {
  "mode": "aniso", "temperature": 1.0, "pressure": 0.1,
  "tdamp": 0.2, "pdamp": 1.0, "tchain": 3, "pchain": 3
}
```

Omitting `mode` preserves isotropic NPT; `"iso"` selects it explicitly.
Temperature is in energy units with Boltzmann's constant equal to one,
pressure in energy/volume, and damping times in timestep units. There
is no automatic conversion of Kelvin, bar or atomic mass units.

## Equations, state and restart

Each piston rate is the derivative of a logarithmic box length, with mass
`W=(N+1)*T_initial*pdamp^2`. Its acceleration is
`[V*(P_aa-P_target)+2*K/(3*N)]/W`. Velocity scaling includes that piston
rate and the shared MTK correction `sum(piston_rates)/(3*N)`. Box/position
dilation is split symmetrically around particle drift, about the origin.

The piston thermostat controls three degrees of freedom with target
kinetic moment `3*T` and first thermostat mass `T_initial*pdamp^2`,
matching LAMMPS. Isotropic NPT instead has one independent volume degree
of freedom. The particle thermostat uses `3*N` degrees of freedom.

`tchain`, `pchain`, `tloop` and `ploop` are positive integers, defaulting
to one. `final_temperature`, `final_pressure` and `ramp_steps` follow
existing absolute-step ramp conventions. Particle thermostat mass follows
target temperature; piston and piston-thermostat masses retain their
initial reference temperature. Stage ramps use local stage steps.

`Frame.npt_rates` contains five values: particle thermostat, x piston,
y piston, z piston, piston thermostat. Chain coordinates, rates and
accelerations remain in `chain_state`. Box arrays are read-only snapshots;
neighbor lists respond to independently changing lengths. Frame pressure
uses completed particle velocities.

For constant targets, `Frame.extended_energy` includes physical energy,
`P*V`, all three piston kinetic energies and thermostat energies. Ramps
return `None`. The CLI supports `--extended-energy`, pressure, volume and
density output. Checkpoint version 16 retains the mode, five rates,
chain state, box and particle state. Earlier checkpoints remain readable.
Restart is exact, including ramps and protocol stage transitions.

## Supported scope

The mode requires a fully periodic orthorhombic cell. All three axes
fluctuate with one shared scalar pressure and damping time. Native force
terms, including ADP, EAM, QEq and PPPM, are supported. Callbacks must
supply six virial components. Cutoffs must remain valid as the box contracts.

Shear/tilt pistons are available in [TriclinicNPT](triclinic-pressure.md).
Deviatoric loading is available in [StressNPT](stress-control.md).
Selected fixed axes,
partial axis coupling, dilation groups and RATTLE-constrained NPT are
not implemented. Isotropic NPT and fixed-cell dynamics retain their
existing conventions.

## Validation and references

The [benchmark](../benchmarks/anisotropic_pressure.py) compares 81-frame
LJ trajectories with single thermostats, chains and ramps, plus a
256-atom, 31-frame ADP nickel run, against LAMMPS 22 Jul 2025 Update 4.
[Measurements](../benchmarks/results/anisotropic-pressure/README.md)

The reference uses `aniso`, `mtk yes`, `fixedpoint 0 0 0` and full `3*N`
temperature degrees of freedom. Separate computes serve the barostat
and thermodynamic output. Sharing the barostat's pressure compute for
output would report its cached value before final thermostat scaling,
rather than completed-frame pressure. Native output is not adjusted to
match that cached value. Metal comparisons use exact conversion constants
from LAMMPS `src/update.cpp`.

An independent ideal-gas check verifies the initial piston acceleration
using `V*P_aa=2*K_aa`. Halving the timestep reduces its error by about four.
Tests also check second-order extended-energy convergence, time reversal,
exact restart before/during/after ramps, malformed state, CLI output and
protocol transitions.

The [LAMMPS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
and [`fix_nh.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
