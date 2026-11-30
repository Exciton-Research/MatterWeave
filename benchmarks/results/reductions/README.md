# Particle, region and local reduction validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.reductions \
  --lmp /path/to/lmp --out benchmarks/results/reductions
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/reductions.md).

[results.json](results.json) retains 1273 matched controls and 2552 source
frames, nine separate audits, 122 independent checks and twelve exact
native ensemble continuations. All matched reduction values agree exactly
in these controls. The largest exact-fraction discrepancy is 3.553e-15;
every independent scalar reduction differs by at most one ULP. Raw data,
decks, source screens, source values and native metadata remain available.

Controls cover nine functioning source modes, scalar/vector/Boolean data,
finite representations, selected/empty groups, region intersections,
moving selection over five frames, two dimensions, tilted/unwrapped cells
and one-based extremum replacements. Explicit source bond-local endpoint
and length arrays validate local-row reduction and selected endpoints.
Empty source sentinels/zero averages are checked separately from native
undefined values. Extrema with replacements use unique criteria; native
stable-ID tie selection is checked independently by unit tests.

Two audits reproduce the missing minabs accumulation branch: source global
minabs remains 1e20 and region minabs remains zero despite positive input
magnitudes. Native returns 0.2. Fixed min/max caps at +/-1e20 are retained
in two further audits. Signed-sum overflow, raw-mean overflow, a squared
term overflowing before mean normalization, and square underflow before
accumulation supply four range audits. The final audit preserves source
openflag selection of all owners rather than the enclosed volume.
Nonfinite source JSON values are strings; raw screens are unchanged.

Independent checks use exact binary fractions for all ten native modes,
including minabs, plus closed owner replacements. Twelve point/sphere/body
NVE/NVT/NPT/Langevin continuations reproduce all modes, selected IDs,
original row indices and extremum owners exactly for both global and
moving-region observations.
