# Berendsen temperature validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [coupling, arithmetic and clocks](../../../docs/berendsen.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.berendsen \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/berendsen
```

[results.json](results.json) records 585 directly matched unchanged-source
controls and 25126 frames. Lab, COM-preserving and partial xz/y thermal
fields span constant/ramped/expression targets, two damping times and
timesteps, equal/mixed masses, full/static/moving groups and free/forced
motion. Eight further controls use dt/tau=1 or 1.5 with positive effective
temperatures. A two-stage source protocol changes dt across an incomplete
interval while retaining an absolute target and moving region.

Maximum position/velocity/kinetic-energy errors are 8.882e-16, 1.333e-15
and 1.999e-15; force entries agree exactly. Maximum pressure error is
4.554e-18. A scalar completed-step replay plus explicit coupling records
agrees with array paths exactly. Summed native action energy agrees with
the source fix's cumulative heat within 3.109e-15. The protocol checks
final positions/velocities and completed kinetic energy at every emitted
boundary frame, with exact restarts at three saved phases.

Thirty-two independent 100-digit recurrences verify free-particle
thermal relaxation, complete piecewise positions/velocities and heat for
four coupling ratios, two targets, both COM modes and two mass patterns.
Maximum path/temperature/energy errors are 3.775e-15, 9.993e-16 and
7.106e-15. The corrected independent checker treats the n=0 recurrence
power as one, including dt/tau=1; the initial Decimal 0**0 failure remains
in the earlier build log and does not change the matched source controls.

Two separate actual source audits start from temperature about 2e-200
with target 1e200. For dt=1e-100, tau=1e100, source produces infinity while
native reaches temperature about one. For dt=1e-200, tau=1e200, source
produces NaN from zero times infinity while native reaches 3e-200. The
combined dimensional temperature increment remains finite. These snapshots
are excluded from matched trajectory totals.

There are 617 exact continuations: 585 matched trajectories, two native
range-audit paths and 30 further native paths. The latter cover all
point/sphere/body ensembles and pressure modes; plain coupling with
Langevin; active MDR history; dynamic charges; and a deleted-input ramp
protocol. Checkpoints retain cached velocity-dependent force phase and
full body/charge/contact/ensemble state. No parent LAMMPS source was modified.
