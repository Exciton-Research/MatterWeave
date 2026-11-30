# Periodic charge updates

Completed with unchanged LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), serial
QEQ/INTERLAYER, Python 3.14.4 and NumPy 2.5.5.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/charge_schedule.py --lmp /path/to/lmp --out /tmp/charge-schedule-results
```

Eight controls compare native `ScheduledCharges` against source QEq
`Nevery`: point and shielded models at intervals 1, 2 and 5, plus selected
active groups with fixed external charges at interval 3. All charge
parameters and nuclear initial conditions match. Source pair energies
receive their explicit atomic `chi*q+eta*q*q/2` self energy. Shielded
controls use source molecule IDs that retain every intended pair and the
same coupling `14.4` and seventh-order taper.

| Measurement over 168 matched frames | Maximum difference |
| --- | ---: |
| Charges | 6.16e-14 |
| Positions | 0 |
| Velocities | 9.37e-17 |
| Forces | 1.07e-14 |
| Complete potential energy | 1.34e-15 |
| Pressure | 1.65e-17 |

An independent neutral heteronuclear dimer has updated charge
`q=2/(135-2/r)` and exactly held charges between updates. Its maximum
charge error is `6.94e-18` over 13 frames, including eight held frames.
Each fixed-geometry relaxation energy change is nonpositive and recorded
individually in `results.json`. Periodic charge updates introduce these
energy changes; NVE total energy and NVT/NPT extended accounting need not
be conserved across the updates.

All 91 continuations are exact: 16 source-matched trajectories resumed
at steps 2 and 5, 72 point/sphere/ellipsoid NVE/NVT/NPT runs, and three
protocol continuations. The protocol retains global update steps 0, 4
and 8 across an off-cycle stage boundary at global step 5, while its
nuclear thermostat ramp retains local time. Separate parameter and
Gaussian files are embedded in `embedded-run.json` and the saved model.
Unit tests additionally remove original input files before continuation.

The archive includes all source decks, parameter files, trajectory
dumps/thermo rows, the protocol's original and expanded input, all 91
checkpoints and per-case measurements. No LAMMPS installation or original
parameter files are needed by the saved native models.
[API and complete-energy scope](../../../docs/charge-schedule.md).
