# Translational viscous-drag validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.viscous_drag \
  --lmp /path/to/lmp --out benchmarks/results/viscous-drag
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/viscous-drag.md).

[results.json](results.json) retains 1120 matched controls and 4032 source
frames, three separate audits, thirty-nine independent checks and sixteen
exact native shape/ensemble continuations. Largest source error divided
by max(1,abs(native)) is 5.552e-16 across force, energy, default virial,
positions and velocities. Inputs, particle data, full-precision dumps/
screens and native records remain available.

The matrix covers points/spheres/bodies/mixed systems, orthogonal/skew/
unwrapped geometry, whole/subset/empty groups, signed/zero gamma, optional
type scaling, two/three dimensions and composition with shifted LJ plus
constant force. The 256 driven/damped trajectories contain nine frames
each. Source finite-body orientation identity is not asserted by center
comparisons. Planar source height is one and native height eight for its
cutoff guard; source virial-pressure values are compared using their own
source volume, rather than conflating distinct volumes.

Thirty-six random 100-digit checks cover the source-compatible discrete
velocity and position formula and instantaneous drag power. Continuous
decay errors at dt .01/.005/.0025 are 1.184e-5, 5.932e-6 and 2.970e-6,
showing the first-order source integration limit. A driven Stokes response
with terminal velocity .5 matches its closed discrete result within
4.441e-16. A central kinetic-energy derivative agrees with removed power
.1 within 6.552e-13; this derivative error is separate from the high-
precision discrete formulas.

Two range audits retain source precomputed gamma*scale overflow/underflow
before velocity multiplication. Native dimensional force and power remain
finite. A parameter audit retains source repeated type rows keeping the
last value while native rejects duplicates. Nonfinite range forces remain
in raw source dumps; native force/power JSON remains finite.

Sixteen point/sphere/body/mixed NVE/NVT/NPT/Langevin trajectories reproduce
positions, velocities, forces, spin/orientations, torques and pressure
after exact binary continuation. Point runs use the new version-27 force-
cache envelope; finite shapes retain their existing versions. The native
dissipative model reports no conservative extended energy.

Additional unit checks save point drag without pressure output and resume
with pressure enabled, reject malformed/missing cached state, and retain
staged/deleted-source behavior. Four further charge-phase combinations
verify version 27 wrapping version 26 under free, NVT, triclinic NPT and
reference-stress NPT control, including charge velocities and pressure.
Eleven historical checkpoint cases continue exactly through the independent
compatibility check. Source accelerated variants and RESPA were not run.
