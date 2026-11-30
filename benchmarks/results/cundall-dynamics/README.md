# Ordered native Cundall integration validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.cundall_dynamics \
  --lmp /path/to/lmp --out benchmarks/results/cundall-dynamics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [ordered dynamics](../../../docs/cundall-dynamics.md) and
[component definitions](../../../docs/cundall-damping.md).

[results.json](results.json) retains 420 matched controls and 1512 source
frames, forty independent checks and fourteen exact native continuations.
Largest source error divided by max(1,abs(native)) is 7.408e-16.
The matrix uses the registered native Cundall modifier in the actual force
sequence. It covers orthogonal/skew/unwrapped geometry, whole/subset/empty
groups, signed linear damping, fixed angular damping, absent/type/particle
scaling, shifted LJ composition and an additional force placed either
after damping or omitted. Ninety-six NVE trajectories contain nine frames
each. Source ordering places damping after the tested base terms and the
optional extra drive after damping. Inputs, data, full-precision dumps and
screens plus native arrays and power diagnostics remain per control.

Thirty-six random 100-digit component/power checks, a closed constant
acceleration/spin trajectory, exact mechanical-work checks and a tiny
correction's distinct ideal/measured powers are retained. An explicit
addition check establishes that the final drive remains undamped. The
[snapshot archive](../cundall-damping/README.md) separately retains three
arithmetic audits of sign underflow, coefficient overflow and near-unit
cancellation.

Twelve absent/type/particle-scale NVE/NVT/NPT/Langevin runs reproduce
positions, velocities, forces, spin, torque and pressure exactly after
checkpoint continuation, retaining ordered models and cached intermediate
integration forces. Two additional continuations retain sliding/rolling/
twisting memory and MDR particle/contact/radius memory exactly. Contact
models receive their original memory index and timestep, and are evaluated
once. The dissipative model reports no conservative extended energy.

Unit tests additionally compare the ordered serial chain exactly against
an explicit snapshot callback, check unchanged base energy/virial and MDR
radius metadata, JSON forms, multiple modifiers, native kernel ordering,
unrequested unrepresentable powers and deleted-source staged continuation.
Energy-gradient minimization is rejected. Accelerated variants, RESPA and
damped minimizers were not executed.
