# Chunk displacement and velocity-correlation validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_correlations \
  --lmp /path/to/lmp --out benchmarks/results/chunk-correlations
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and explicit references](../../../docs/chunk-correlations.md).

[results.json](results.json) retains 240 matched controls and 2160 source
trajectory frames, two separate audits, eighteen independent checks and
twelve exact native ensemble continuations. Largest MSD/VACF error divided
by max(1,abs(native)) is 4.548e-18. Raw decks, data, screens, references,
source observations and native results remain available.

Controls include initial lag zero and eight subsequent steps, force-free
and constant-force trajectories, four particle representations, groups,
label zero, gaps, empty chunks, orthogonal/tilted/unwrapped cells and two
dimensions. These compare COM trajectories; source point-center NVE does
not establish agreement of finite-body rotational trajectories. Both
per-axis and total MSD/VACF values are compared for every chunk.

Eighteen closed constant-force checks verify mass-center displacement and
nonconstant velocity correlations with largest absolute error 4.067e-16.
Unit checks additionally cover owner/chunk permutations, strict membership
and mass checks, subnormal means, large mass ratios, signed-sum range and
reference-file validation.

The large-origin audit shifts one owner by 1/128 at origin 2**45, with
masses 1 and 3. Native retains COM displacement 1/512 and MSD 1/262144;
source separately rounded COM subtraction gives zero. The mass audit uses
two valid masses 1e308. Source's total dimensional mass overflows, giving
NaN MSD and zero VCM. Native retains finite centers and VACF 1e-300.
Nonfinite source JSON entries are strings; raw output is unchanged.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations restore both
the trajectory and its separate fixed-reference JSON. Chunk labels, owner
identities, masses, displacements and velocity products agree exactly with
uninterrupted observations. Reference files do not alter trajectory or
thermostat state and must not be recaptured at the restart time origin.
