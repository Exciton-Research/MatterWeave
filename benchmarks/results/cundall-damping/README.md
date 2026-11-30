# Cundall force/torque damping validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.cundall_damping \
  --lmp /path/to/lmp --out benchmarks/results/cundall-damping
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/cundall-damping.md).

[results.json](results.json) retains 720 matched controls, 1944 source
frames, three separate arithmetic audits and 39 independent checks. The
largest source error divided by max(1,abs(native)) is 7.321e-16.
The matrix covers orthogonal/skew/unwrapped geometry, whole/subset/empty
groups, signed/zero/super-unit linear coefficients, three angular
coefficients, absent/type/particle scaling and composition with shifted LJ
plus constant force and torque. Seventy-two NVE trajectories contain nine
frames each. Full-precision source input, data, dumps and screens plus
native arrays and ideal/measured power remain available per control.

Thirty-six random force/torque/power checks agree exactly with independent
100-digit formulas after final rounding. The closed constant-drive case
starts at x=0, vx=1, omega_z=1 with mass 2 and radius .5. Damped force 1
and torque .15 give x=1.25, vx=1.5 and omega_z=1.75 at time one, within
accumulated velocity-Verlet rounding. A separate closed work check gives
removed power 2.5 exactly. A correction below the force's stored resolution
has ideal power 1e100 and measured power zero, preserving this distinction.

Separate source audits retain a negative force-velocity product that
underflows to negative zero, coefficient overflow before a finite force
product, and near-unit coefficient rounding that discards a finite residual.
Native exact intermediate products and sign comparisons retain their
finite results. These controls establish arithmetic behavior, rather than
physical validity at extreme parameter values.

This feature is an explicit snapshot operation. Benchmarked trajectories
use an explicit evaluation callback that damps the chosen base terms and
retains their energy/virial. The [ordered native integration archive](../cundall-dynamics/README.md)
separately checks the registered model and checkpoint continuation.
The snapshot operation itself carries no checkpoint state. Source ordering is matched with damping after all tested
force/torque terms. Accelerated variants, RESPA and damped minimizers were
not executed.
