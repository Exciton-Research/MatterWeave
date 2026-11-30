# Volume-preserving deformation validation

Reproduce from the package root with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.volume_deformation --lmp build/reference-active/lmp \
  --out /tmp/volume-deformation-reproduction
```

results.json records the source revision and executable hash. Source inputs,
full-precision outputs, resolved native inputs and checkpoints are retained.

The 224 matched configurations provide 2,912 source trajectory frames. They
cross seven volume/driver choices (covering every free single axis and pair),
initial cell geometry, x/none remapping, all/selected owners, free/Morse forces
and two timesteps. Drivers include velocity, true and engineering strain rates
and combined shear. Source volume dimensions use units box and flip no.

Twenty-eight independent 100-digit cell/affine maps check volume, aspect
ratios and full/partial/no coordinate remapping. Eighteen native point/sphere/
body NVE/NVT/Langevin controls include pressure observation on/off. Three
deleted-input protocols check four interior/boundary locations each.
All 254 complete physical checkpoint continuations are exact.

Frozen reference volume and aspect ratio are embedded in the native model.
The documented continuous-unwrapped and cached-force deformation conventions
apply. Source comparisons use primary-cell representatives without boundary
crossings. CLI and source/wheel validation are recorded beside raw artifacts.

Source and installed-wheel suites passed all 2,249 tests (407.144 s and
406.842 s). Standard-library-only tests passed in 73.457 s with 720 optional
skips. Thirteen deformation tests, eleven historic checkpoints, CLI phase
continuations, current-cell observations, whitespace and scoped style passed.
The installed wheel SHA-256 is recorded in validation.json.
