# Group arithmetic-force averaging validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.average_force \
  --lmp /path/to/lmp --out benchmarks/results/average-force
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source references](../../../docs/average-force.md).

[results.json](results.json) retains 1400 matched controls, 5040 source
frames, three separate arithmetic audits, forty independent checks and
sixteen exact native continuations. Largest source error divided by
max(1,abs(native)) is 1.986e-15. The matrix covers point/sphere/body/mixed
owners, orthogonal/skew/unwrapped geometry, whole/subset/empty groups,
preserved/zero/mixed/step/cell-geometry offsets, moving regions, shifted
LJ and constant forces, and later additive drives. Three hundred twenty
NVE trajectories contain nine frames each. Energy, retained base virial,
original selected totals, force-stage arrays, center positions and
velocities are compared. Inputs, data, full-precision dumps/screens and
native means, offsets, totals and work remain available per control.

Thirty-six random 100-digit mean/offset/work cases agree exactly after
final rounding. A closed mass-(1,3) pair under baseline acceleration one
has forces (1,3), which average to (2,2). At time one its positions are
(1, 2+1/3) and mass center two within 3.109e-15; accelerations differ,
confirming arithmetic force averaging rather than mass weighting. A
closed redistribution preserves net force while adding mechanical power
two. Offset .5 on two owners changes net force by one exactly. An empty
selected group leaves supplied forces unchanged without evaluating 1/s
at step zero.

Separate audits retain overflow of a source sum before a finite mean,
rounding of the source mean before a nearly cancelling offset, and a
finite per-owner result with an unrepresentable extensive total. Native
means and offsets remain exact until final force rounding. Requested
diagnostics that cannot fit are recorded as null with an explicit reason;
the force-only control does not claim such totals are representable.
Source nonfinite fields remain in dumps/screens and are strings in JSON.

Sixteen point/sphere/body/mixed NVE/NVT/NPT/Langevin trajectories reproduce
positions, velocities, forces, spin/angular momenta, quaternions, torques
and pressure exactly after native continuation. Ordered models, equal
offsets, parameters and cached integration forces are embedded. Current
cell lengths in offset expressions follow barostat motion. Source
comparisons measure center motion, without claiming source orientation
equality. Unit checks also cover direct pair/bond kernel order, JSON
forms, bounded iterators and deleted-source staged continuation. Static final zero-offset minimization has a
[separate archive](../projected-minimization/README.md). General driven
energy-gradient minimization is rejected. Accelerated variants, RESPA
and source minimization were not executed for this model.
