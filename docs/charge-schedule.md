# Periodic charge equilibration

`ScheduledCharges` / `scheduled_charges` equilibrates a complete native
charge-energy model at an explicit integer step interval. Between updates,
charges stay fixed while the parent supplies energy, forces, torques and
cell work at the current geometry.

```python
from matterweave import ScheduledCharges, ChargeEquilibration

energy = ChargeEquilibration(((1,2.,60.), (2,4.,75.)), cutoff=3.2)
model = ScheduledCharges(energy, every=5)
```

```json
{"style":"scheduled_charges", "every":5,
 "model":{"style":"qeq", "coefficients":[[1,2,60],[2,4,75]], "cutoff":3.2}}
```

The [runnable example](../examples/charge-schedule.json) specifies the
initial charges, nuclear velocities and five-step update interval.
The parent retains all explicit charge parameters, units, active sites,
total-charge constraints, fields, cutoffs and exclusions.

## Schedule and complete energy

`every` is a positive integer and defaults to one. An update occurs when
`(step+step_offset) % every == 0`. `step_offset` defaults to zero and may
be a nonnegative integer to shift the phase. Step zero therefore normally
performs a full equilibrium solve. Starting from an off-cycle step retains
the supplied charges, including their supplied selected-group charge sum,
until the next scheduled solve. No extra initial relaxation or charge
projection is inserted.

At an update, the parent's existing equilibrium solver sets charges and
checks its own convergence and stability conditions. Other selected/fixed
site conventions remain unchanged. At every force call, including held
steps, the parent's complete energy is evaluated at the current charges.
Atomic self energies and geometry-dependent overlap/core terms remain
included. Polarizable parents continue to relax induced dipoles at the
current held charge vector.

Supported parents are `ChargeEquilibration`, `LongRangeQEq`, `QTPIE`,
`RelativeQEq`, `StreitzMintmire`, `SlaterQEq`, `CTIP`, `COMB`, `COMB3`, `ReaxFF`,
`PolarizableQEq` and `ReactivePolarization`. ReaxFF accepts its `qeq`,
`qtpie` and `qeq_relative` energies. ACKS2's kinetic-component constraints
can change with geometry and are outside this held-charge wrapper.
Additional charge-dependent companion potentials are rejected because
they would change the complete equilibrium functional.

Charge updates can release energy at a fixed nuclear geometry. Therefore
the nuclear-plus-potential energy need not be conserved across updates.
NVT/NPT extended-energy output retains the thermostat/barostat accounting
and these charge-relaxation jumps; it is not a conserved quantity for a
nontrivial schedule. Within a held interval, the reported forces and work
are the derivatives of the stated fixed-charge energy. No charge velocity
or fictitious charge kinetic energy is introduced.

## Dynamics, protocols and restart

The wrapper uses the scalar and NumPy point/sphere/ellipsoid integrators,
their supported constraints and nuclear thermal/pressure controls.
Minimization requires the equilibrium parent directly; a discrete dynamics
schedule is rejected there. Every-one dynamics reproduces the parent
model exactly.

Staged protocols preserve the global charge-update phase across stage
boundaries. Temperature/pressure ramps still begin at each stage's local
zero as before. The phase shift and nested model are embedded in the
saved stage settings, so a restart just before, at or after an update
continues exactly. Changing the nuclear ensemble does not trigger an
extra off-cycle charge solve. Parent parameter files, including separate
Gaussian exponent files, are expanded before persistence.

Ordinary checkpoints retain the charges, step and complete nested model;
the existing particle/ensemble formats suffice. The schedule has no hidden
history or random state. Model/file validation and parent restrictions
still apply to every instantaneous state, including long-range neutrality
requirements. Auxiliary XL predictors and truncated inner solves are
separate extensions.

## Validation and references

The [finished benchmark](../benchmarks/results/charge-schedule/README.md)
compares point/shielded QEq schedules at intervals 1, 2 and 5, plus
selected active groups at interval 3, against unchanged source `Nevery`
dynamics. Across 168 frames, charge/force/complete-energy differences are
at most `6.16e-14` / `1.07e-14` / `1.34e-15`, and positions agree exactly.
Source pair energies receive their explicit atomic self energy. Measured
relaxation energy changes are retained separately. An independent dimer
formula checks equilibrium updates to `6.94e-18`, with eight exactly held
frames. All 91 benchmark continuations are exact, including point/sphere/
ellipsoid NVE/NVT/NPT and a protocol whose stage boundary lies off-cycle.
Tests add scalar/array agreement, off-cycle initial states, phase shifts,
Langevin, pressure modes, invalid inputs and deleted-file continuation.

References: LAMMPS [charge-equilibration manual](https://docs.lammps.org/fix_qeq.html)
(`Nevery`) and `src/QEQ/{fix_qeq,fix_qeq_point,fix_qeq_shielded}.cpp`,
including their `setup_pre_force` and step-modulo checks, plus
`src/REAXFF/fix_qeq_reaxff.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The complete-energy conventions are documented with
[QEq](charge-equilibration.md), [overlap models](overlap-charges.md),
[long-range QEq](longrange-qeq.md), [COMB](comb.md), [ReaxFF](reaxff.md)
and [joint response](reactive-polarization.md).
