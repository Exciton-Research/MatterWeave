# Screened electrostatic image-sum validation

Reproduce from the package root with NumPy and the unchanged KSPACE,
DIPOLE, ASPHERE and MOLECULE source executable:

```sh
python3 -m benchmarks.ewald_real_images \
  --lmp build/reference-active/lmp --out /tmp/ewald-real-images-reproduction
```

results.json records the source revision and executable hash. Raw source
inputs, full-precision outputs, native inputs and checkpoints are preserved.

Thirty-two matched static source configurations cross point/multipole,
one/two owners, orthogonal/tilted cells, two cutoffs and two splitting values.
Maximum errors are 1.165e-8 energy, 7.908e-9 force, 9.988e-10 torque and
2.449e-9 pressure. Source uses its erfc polynomial and native uses library
and stable series kernels. Separate native nine-frame continuations are
not claimed as source trajectory comparisons.

Twelve independent explicit double-neighbor sums include translated pair
and self connections. All energies, forces, torques and nine work components
agree within 4.858e-17. Matching full/real/reciprocal partitions agree within
4.164e-17, with selected correction images strictly inside the real cutoff.
Four derivative controls cover both geometries and one/two owners; maximum
errors are 1.442e-11 force, 3.242e-13 torque and 6.274e-12 cell work.
Six further NVE/NVT/NPT controls cover both geometries. All 50 complete
physical checkpoint continuations are exact.

Source controls use unweighted interactions. Translated pair/self weights
are checked against the independent lattice oracle. Unit coverage also
checks partly periodic cells, explicit bounds and open-system fallback.
CLI and package-wide results are recorded beside these raw artifacts.

The source and installed-wheel suites each passed all 2,211 tests
(476.992 s and 430.302 s). Standard-library validation passed in 108.615 s
with 709 NumPy-dependent skips. Five focused image tests, eleven historic
checkpoints, complete CLI continuations, style and parent whitespace passed.
