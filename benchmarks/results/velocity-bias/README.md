# Streaming velocity field validation archive

Reproduce with NumPy and serial LAMMPS containing MOLECULE and ASPHERE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.velocity_bias \
  --lmp /path/to/lmp --out benchmarks/results/velocity-bias
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/velocity-bias.md).

[results.json](results.json) retains 294 matched controls, 294 initial
static source frames, 34 independent checks and twelve exact native
continuations. Each source input runs zero steps. Raw data, decks, screen
output, source temperatures/tensors, prescribed native velocity fields
and composed kinetic metadata remain available. The largest matched
error divided by max(1,abs(native)) is 3.109e-15; the largest independent
absolute affine-field error is 5.56e-17.

Controls cover all nine ramp velocity/coordinate axis pairs, box and
explicit lattice units, selected/single/empty groups and orthogonal,
skew and unwrapped coordinates. Deformation controls prescribe both
normal and tilt rates or shear alone, with default, partial or COM
internal temperatures. Point, sphere, ellipsoid and mixed states are
checked. Source true normal rates and engineering tilt rates are defined
at initialization; native inputs use their actual Hdot derivatives and
the lower-origin velocity. KOKKOS source variants use the same field map.

Independent checks use literal 100-digit tilted-coordinate equations,
length/time unit changes from 1e-200 through 1e200, and a closed clamped
ramp. Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations preserve
the prescribed fields and all composed kinetic measurements exactly.
These are observation fields and do not claim that the trajectory itself
uses deformation dynamics or SLLOD.
