# Seeded velocity initialization validation archive

Reproduce with NumPy and serial LAMMPS containing ASPHERE, MOLECULE and RIGID:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.velocity_initialization \
  --lmp /path/to/lmp --out benchmarks/results/velocity-initialization
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/velocity-initialization.md).

[results.json](results.json) retains 728 matched source controls, 728
initialized static source frames, one separate source audit, twelve
independent checks and twelve exact native continuations. Raw data, decks,
screens, before/after velocity and spin dumps and full native random-draw
and normalization records remain available. The largest velocity difference
is 1.485e-14; the largest kinetic error divided by max(1,abs(native)) is
2.404e-14. All source spin dumps are unchanged by velocity creation.

Controls cover uniform and Gaussian distributions in all, serial local and
geometry streams; seeds 1, 71219, 81797, 2147483646 and the geometry-only
endpoint 2147483647; both momentum flags, addition, zero/positive targets,
groups, finite particles, tilted/unwrapped coordinates and two dimensions.
Explicit extra degrees and actual source SHAKE counts are checked.
Binary-exact coordinates and cells isolate geometry hashing from unrelated
read/remap rounding. Native supports gapped/wide IDs through sorted rank
in all mode, with separate unit checks for storage permutation and subsets.

Independent tests use modular jump-ahead through draw 10000, three seeds
in 100-digit Gaussian polar equations, mass-scaled raw distribution moments
from 12288 samples each, and native mass limits 1e-309 through 1e308.
Distribution moment checks are finite deterministic sample checks, not
claims of statistical independence or random-number certification.

The source audit uses sixteen normal positive masses 3e-308. Its raw
velocity-square arithmetic overflows before mass multiplication, causing
the normalized field to collapse to temperature zero. Native factored
kinetic moments keep the requested temperature 0.2.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories produce identical
seeded initialized states and diagnostics after midpoint continuation,
including geometry streams and additive initialization. These operations
are applied to saved snapshots; they do not alter the underlying integrated
trajectory or its random thermostat stream.
