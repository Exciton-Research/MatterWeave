# Finite-particle kinetic validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.finite_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/finite-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source vector](../../../docs/finite-kinetics.md).

[results.json](results.json) retains 145 matched controls and 290 static
source frames, one separate audit and seven independent checks. Largest
temperature/vector difference divided by max(1,abs(native)) is 2.776e-17.
Raw decks, data, screens and native/source results are retained.

Controls cover spheres, ellipsoids, mixed finite slots, selected/empty
groups, combined/rotation-only modes, COM/partial/ramp biases, explicit
extra DOF and two dimensions. Planar inputs have zero transverse spin;
mixed source selections contain only finite slots. Sphere densities are
followed by explicit per-owner mass settings to preserve input masses.

Independent checks use 100-digit quaternion/principal-inertia calculations
for physical world tensors, closed sphere energy limits, reciprocal extreme
mass/spin units and mixed point/body energy additivity. The source vector's
body components and off-diagonal inertia factors are retained separately
from the native world tensor.

The separate audit uses mass 1e-200, radius 1 and omega_x=1e200. Source's
scalar temperature is infinite after squaring omega first. Its differently
ordered vector entries remain finite and match native exactly; native
temperature is 1.3333333333333334e199.
