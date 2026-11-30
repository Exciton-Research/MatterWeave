# Group rotational moment validation archive

Reproduce with NumPy and serial LAMMPS containing ASPHERE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.mass_rotation \
  --lmp /path/to/lmp --out benchmarks/results/mass-rotation
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions](../../../docs/mass-rotation.md).

[results.json](results.json) contains 48 source controls, 96 static frames,
nine independent checks and twelve exact native continuations. Static
inputs run one step without integration to check repeated invocation.
Raw atomic/sphere/ellipsoid data, source decks, screen output and measured
values are retained. Source inertia and angmom include intrinsic finite
contributions following its 2 Sep 2026 convention.

Controls cover all/partial/singleton/empty groups in orthogonal, skew and
explicitly unwrapped geometries. Particle shapes include points, rotating
spheres, oriented ellipsoids and mixed point/ellipsoid slots. Explicit
data densities reproduce the actual unequal masses. Native outputs also
retain their point-center and orbital components.

Independent checks use 100-digit point moments, closed rotated principal
inertias and intrinsic spin sums. A rigid-rotation case verifies L=I*omega
and rotational kinetic energy=omega.L/2. Additional unit tests cover
boosts, dimensional scaling and intermediate product overflow.

Continued point, sphere and body trajectories in NVE, NVT, NPT and Langevin
compare whole-group and subgroup measurements exactly after midpoint
checkpoint continuation.
