# Line/plane force-projection validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.force_projection \
  --lmp /path/to/lmp --out benchmarks/results/force-projection
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/force-projection.md).

[results.json](results.json) retains 840 matched controls, 3024 source
frames, seven separate arithmetic audits, forty independent checks and
thirty-two exact native continuations. Largest source error divided by
max(1,abs(native)) is 1.986e-15. The matrix covers line/plane modes, three
directions, point/sphere/body/mixed owners, orthogonal/skew/unwrapped
geometry, whole/subset/empty groups, shifted LJ/constant-force composition
and later unprojected drives. One hundred ninety-two NVE trajectories
contain nine frames each. Source store/force is invoked before projection,
and compute reduce samples its selected original totals. Energy, retained
base virial, pre-projection sums, force arrays and center motion are
compared. Inputs, data, full-precision dumps/screens and native original/
resulting totals and work diagnostics remain per control.

Thirty-six random 100-digit projection/work checks agree exactly after
final rounding. Closed axis-projected acceleration matches position and
velocity within 1.066e-14 at time one and retains initial velocity outside
the allowed subspace. Complementary line/plane forces for F=(1,2,3) and
d=(1,1,0) are exactly (1.5,1.5,0) and (-.5,.5,3). Direction sign reversal
and exact powers-of-two scaling by 2^900 and 2^-900 preserve native forces
exactly.

Seven separate audits cover source squared-direction overflow (both
modes), squared-direction underflow and source rejection of valid nonzero
directions (both modes), dot-product overflow before finite results (both
modes), and loss of a tiny plane residual near parallel alignment. Native
raw-direction ratios and subtraction remain exact until final rounding.
Source nonfinite arrays remain in dumps/screens and are strings in JSON.
These audits check arithmetic behavior, rather than physical constraints
on positions or velocities.

Thirty-two line/plane point/sphere/body/mixed NVE/NVT/NPT/Langevin runs
reproduce positions, velocities, forces, spin/angular momenta, quaternions,
torques and pressure exactly after native continuation. Raw direction,
mode, selected IDs, model order and cached forces are embedded. Source
comparisons measure center motion, without claiming equal orientation
trajectories between distinct rotation methods. Unit tests additionally
cover direct pair/bond kernel order, finite force from an unrepresentable
normalized direction ratio, no force-norm growth, orthogonality, JSON,
input/work bounds and deleted-source staged continuation. Static final subspace minimization has a
[separate archive](../projected-minimization/README.md). Accelerated variants, RESPA and source
minimization were not executed for this model.
