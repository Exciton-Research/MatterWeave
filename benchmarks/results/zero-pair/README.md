# Zero pair interaction validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.zero_pair --lmp /path/to/lmp \
  --out /tmp/zero-pair-reproduction
```

results.json records the parent revision and executable hash. All source
inputs, data files, owner dumps, local pair dumps and screen output remain
beside native input archives and complete checkpoints. The reference used
an unchanged MC/MOLECULE build; pair zero is a core style.

Seventy-two matched source controls (144 frames) cross two cells, geometric,
arithmetic and sixth-power mixing, uniform/type-specific cutoffs, half/full
settings and three exclusion choices. The exclusion controls distinguish
pairs with both weights zero from pairs retained by their Coulomb weight
when their LJ weight is zero. All physical pair identities match exactly.
The largest absolute geometric/position/velocity discrepancy is 1.777e-15.
Source local energy and all force components are exactly zero.

Source pair/local requests its own half neighbor list, even when pair zero
requests a full list. Native full output is verified as both directions of
the same observed physical source pairs, with reversed displacement and
IDs. This does not claim that source pair/local emits a full list. Native
observations use stable State row order; source neighbor order is normalized
by actual particle IDs when comparing geometry.

Twenty-seven independent 100-digit controls verify all three cutoff mixing
rules across nine dimensional pairs, including products and powers outside
floating-point range whose resolved cutoff is finite. Six further 100-digit
controls independently enumerate the exact dense type-dependent neighbor
graph in half/full modes. Four explicit range controls cover squared-distance
underflow/overflow, coincident owners and strict cutoff boundaries.

Four deleted-input import controls cross Pair Coeffs/PairIJ Coeffs with
ordinary/nocoeff conversion. They retain global defaults for type-only rows,
full output settings and complete nonbonded exclusion graphs. All 76 complete
native physical checkpoint continuations are exact. Focused tests also check
the restored observer's pair identities and full-list behavior, plus four
embedded protocol checkpoints including both boundary frames.

CLI checks compare source and installed-wheel CSV/extended XYZ bytes within
each scalar/NumPy backend. Scalar and NumPy numeric output agrees within
4e-14 absolute. A NumPy checkpoint at step 13 resumes to step 16 with exact
physical state, type cutoffs, full output, exclusions and neighbor observations.
See cli/verification.json and validation.json for complete validation results.

All 2175 source tests passed in 410.117 seconds and all 2175 installed-wheel
tests passed in 441.577 seconds. The standard-library suite passed in
66.396 seconds with 697 NumPy-dependent skips. All 194 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
