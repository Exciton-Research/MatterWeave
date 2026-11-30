# Collective group rotation validation archive

Reproduce with NumPy and serial LAMMPS containing ASPHERE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.group_rotation \
  --lmp /path/to/lmp --out benchmarks/results/group-rotation
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and rank conventions](../../../docs/group-rotation.md).

[results.json](results.json) retains 50 matched controls, 100 static source
frames, three separate source audits, thirty independent checks and twelve
exact native continuations. Static inputs run one step without integration
to check repeated invocation. Data, input decks, screen output, source
omega vectors and full native results remain available.

Source controls cover whole/partial/singleton/empty groups, point/sphere/
ellipsoid/mixed states, orthogonal/skew/unwrapped coordinates and full/linear
rigid rotations. The default source omega variable excludes intrinsic spin;
native outputs retain both conventions explicitly. Independent NumPy solves
check arbitrary configurations and intrinsic finite-spin systems, with
additional closed rigid velocity and energy identities.

Source audits scale the same near-linear geometry and velocity together.
Its dimensional determinant branch drops omega_x at scales 0.1 and 1 but
retains it at scale 10. Native keeps rank three and omega_x approximately
0.1 at each scale. Source branch predictions are recorded independently.

Continued point, sphere and body trajectories in NVE, NVT, NPT and Langevin
retain exactly equal velocities, energies, ranks and residual momenta after
midpoint checkpoint continuation, with and without intrinsic spin.
