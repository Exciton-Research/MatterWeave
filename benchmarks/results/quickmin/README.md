# QuickMin validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [algorithm, geometry and phase](../../../docs/quickmin.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.quickmin \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/quickmin
```

[results.json](results.json) records 409 directly matched unchanged-source
controls and 24909 sampled iteration configurations. Sixty-step traces
span points/spheres, mixed masses, orthogonal/skew/unwrapped cells,
full/half/empty groups, two timesteps/stiffnesses, two displacement caps
and all fixed mask, group-average and line/plane projectors. Additional
heterogeneous springs exercise coupled restricted directions. A twenty-step
small-force trace verifies momentum growth before coordinates can move.
Maximum position/force/energy errors are 3.340e-13, 6.670e-13 and 1.444e-14.
Native initial convergence can return before the prescribed source count;
its equilibrium pose supplies the remaining identical source samples.
Actual native/source iteration counters remain recorded separately.

Forty-three independent checks include 24 100-digit explicit-Euler/quench
recurrences, with position/energy errors at most 5.394e-16 and 4.441e-16;
16 projected quadratic minima, with maximum position residual 1.976e-10
at force tolerance 1e-10; a closed dipolar rotor and distance-constrained
dimer; and a scaled angular-cap probe. The latter preserves a finite
.1-radian increment when the raw artificial angular norm exceeds floating
range. Its maximum quaternion error is 1.527e-16.

Two separate actual source audits retain a finite-kick loss and an
ignored evaluation budget. With mass/force 1e300 and dt=1e-100, source
leaves x=1e-200 while native reaches x=2e-200 after two steps. Source
separates dt/m before multiplying by force. With maxeval=1, source still
advances four iterations; native performs only its initial evaluation.
The inspected KOKKOS loop shares both code patterns but was not executed.

Forty-eight exact follow-up continuations span point/sphere/body/mixed
systems over NVE/NVT/Langevin and all pressure modes; relaxed dipolar
orientation over all those ensembles; constrained NVE/NVT/Langevin;
relaxed adiabatic charges; and a deleted-input minimization/MD protocol.
These continue completed minimizations, retaining real MD phase and full
physical checkpoint state. Artificial minimization velocities are neither
returned as MD velocities nor checkpointed halfway through minimization.

The earlier unscaled angular calculation rejected a finite capped step;
its native checkpoints/results remain under before-scaled-angular-cap.
The finished implementation and refreshed native checks use dimensional
angular products and scaled norms. An initially unbounded rational oracle
was replaced by a 100-digit decimal recurrence; its interrupted test log
is retained in build. All source traces and audit inputs/screens remain
here. No parent LAMMPS source was modified.

The earlier premature stall check and its validation remain under
before-momentum-growth. The finished implementation permits sub-ULP
displacements while artificial momentum is still increasing.
