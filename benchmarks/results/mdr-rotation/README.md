# Rotating MDR boundary validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [contact velocity and source conventions](../../../docs/mdr-rotation.md).

Use the [isolated tighter-root builder](../mdr-facets/README.md), then run:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.mdr_rotation \
  --lmp /path/to/unchanged/lmp --tight-lmp /path/to/audit/lmp-tight \
  --out benchmarks/results/mdr-rotation
```

[results.json](results.json) contains 377 unchanged-source controls and
30537 matched frames. Fifteen geometries cover planes, spherical surfaces,
open cylinders and multi-face enclosures. Steady, oscillating and combined
translation/rotation span both damping laws, both tangential laws and
zero/nonzero adhesion. Fifteen controls begin with a nonzero orientation,
and two active-contact trajectories cross periodic boundaries in orthogonal
and skew cells. Source inputs use unit rotation axes and equivalent separate
primitive facets where needed. Native retains original regions and raw
axis vectors. All unchanged-source controls satisfy the same 1e-8 check.

An additional 180 adhesive controls, 14580 frames, use the explicitly
identified tighter-root source from the previous archive. They confirm
consistency and do not increase the unchanged-source totals. Adhesive
unchanged-source rows reference the corresponding checked native restart.
Largest unchanged-source force/property errors are 5.611e-11 and 3.446e-11;
the tighter-root values are 3.527e-11 and 3.385e-11. Radius differences are
at most 1.111e-16.

Twenty-seven independent 100-digit sphere surface-velocity calculations
cover axes, radii and contact directions. Largest error is 1.388e-17.
The raw-axis audit retains a .15765 force mismatch for axis (1,2,3), versus
2.334e-13 for the unit vector. Source geometry uses its normalized axis,
while imposed angular velocity uses its raw vector. Both complete inputs
and source trajectories are retained.

A snapshot-only angle-difference audit records actual nonfinite source
forces and finite native forces for opposing 1e308 angles over wall_dt=1e308.
The native surface-relative speed is 4. Its zero-step evaluations are not a
large-timestep trajectory. The earlier active-dump/reset setup failure is
retained under before-reset-setup and marked invalid as numerical evidence.

There are 398 distinct exact continuations: 377 matrix/winding trajectories,
eighteen extra NVT/Langevin runs, two compatible periodic selected-axis NPT
runs and a deleted-input NVE/NVT protocol with active contacts. The protocol
retains all facet histories, raw pose phase, radii, forces, spin and pressure
across its stage change. Inputs, screens, owner/property dumps, checkpoints
and audit records are retained. Rotating periodic fields follow primary-
cell coordinates. Boolean/deforming boundaries and distributed/accelerated
kernels were not executed.
