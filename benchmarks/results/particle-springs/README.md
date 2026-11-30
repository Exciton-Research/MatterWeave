# Individual particle spring validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.particle_springs \
  --lmp /path/to/lmp --out benchmarks/results/particle-springs
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/particle-springs.md).

[results.json](results.json) retains 1148 matched controls and 4060 source
frames, three separate range audits, forty independent checks and twelve
exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 5.685e-15 across positions, forces and spring energy.
Raw source decks/data/screens, owner dumps, serialized models and native/
source evaluations are retained.

Static controls compare two snapshots; NVE controls compare nine frames.
The matrix covers all seven Cartesian directions, full/partial/single/
empty selections, two positive stiffnesses, four finite representations,
two dimensions and orthogonal/tilted/unwrapped cells. Source fix_modify
energy yes includes its restraint energy. Source point-center trajectories
do not establish matching finite-body rotational integration.

Thirty-six random 100-digit energy/force checks have largest absolute
error 6.939e-18. Independent unequal-mass oscillators at time .08 have
position errors 1.599e-8, 3.998e-9 and 9.994e-10 at dt .01, .005 and
.0025, demonstrating second-order convergence. Directional minimization
reaches energy 8.947e-23 and force norm 8.460e-12 in 48 iterations while
leaving the unrestrained z coordinates unchanged.

Separate audits retain source energy loss at displacement 1e-200 and
stiffness 1e200, and source infinite squared-displacement energy at 1e200
and 1e-200, respectively, while both native energies and all forces fit.
A third audit has two owners displaced by .9 at K=1.7e308: source sums
twice the spring energy before its final multiplication by .5 and
returns infinity; native energy remains about 1.377e308. Nonfinite source
JSON entries are strings; raw screens and dumps are unchanged. The same
square/sum ordering occurs in both the inspected base and KOKKOS source;
runtime controls use the compiled base style.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations preserve
original per-ID reference coordinates, positions, velocities, forces,
spin/orientation, energies and pressure exactly. Unit tests independently
check Cartesian and all nine affine derivatives for every direction,
shape/mass/order changes, missing/extra owners, bounded reference input,
inactive coordinates and staged JSON continuation after deleting its
original input. Default excluded source virial and native full position
work are documented separately.
