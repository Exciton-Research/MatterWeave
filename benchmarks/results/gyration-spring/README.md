# Radius-of-gyration spring validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.gyration_spring \
  --lmp /path/to/lmp --out benchmarks/results/gyration-spring
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/gyration-spring.md).

[results.json](results.json) retains 1176 matched controls and 3864 source
frames, five separate range audits, forty independent checks and twelve
exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 1.784e-15 across positions, forces, gyration radii and
target scalars. Raw decks, data, screens, owner dumps and serialized
native/source results are retained. The source fix scalar is the target
radius, not energy; no source thermodynamic energy match is claimed.

Static controls compare two snapshots. NVE controls compare nine frames.
Cases include four finite representations, signed/zero stiffness and
targets, NULL capture, full/partial/single/empty groups, two dimensions and
orthogonal/tilted/unwrapped cells. Native and source use primary-center
orbital coordinates, excluding sphere/body size and spin. Point-center
NVE checks do not claim matching finite-body rotational integration.

Thirty-six 100-digit radius/energy/force checks have largest absolute
error 6.662e-16. Closed equal-mass radius oscillators at time .08 have
position errors 4.265e-9, 1.067e-9 and 2.666e-10 at dt .01, .005 and
.0025, demonstrating second-order convergence. Minimization reaches
radius .6000000000228201 against target .6, energy 2.084e-22 and force norm
9.171e-12 in 104 iterations. This is a native extension: source spring/rg
is not invoked during minimization.

Separate audits retain source squared-radius underflow/overflow at
lengths 1e-200/1e200 paired with stiffness 1e200/1e-200; overflow of the
2*K prefactor at K=1e308 while native energy and forces fit; total-mass
overflow; and rounded world-coordinate mass centers near origin 2**45.
The last audit has source radius .47141171379829966 versus native
.4714045207910317. Nonfinite source JSON entries are strings; raw output
is unchanged. The tiny-length audit also retains negative-outside-box
files from an initial rejected nonperiodic input; the final matched/audit
inputs put both owners inside the source box. The rejected setup is
excluded from all result counts.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations retain target,
positions, velocities, forces, spin/orientation, energies and pressure
exactly. Independent unit tests check all Cartesian and nine affine
energy derivatives, zero net force and orbital torque, rigid transforms,
coincident/empty groups, mass ranges spanning 600 decimal orders and
staged JSON capture after deleting its original input. Default source
pressure exclusion and native position work are documented separately.
