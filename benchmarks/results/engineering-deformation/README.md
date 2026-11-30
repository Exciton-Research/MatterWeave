# Engineering strain and target-cell validation

Reproduce with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.engineering_deformation --lmp build/reference-active/lmp \
  --out /tmp/engineering-deformation-reproduction
```

results.json records the source revision and executable hash. Source inputs,
full-precision outputs, resolved native inputs and complete checkpoints remain
archived, with engineering and endpoint case prefixes preserving provenance.

The 192 engineering cases and 32 endpoint cases provide 2,912 matched source
frames. They cross axial/shear/mixed strain modes, initial cell geometry,
x/none remapping, all/selected owners, free/Morse forces and two timesteps.
Source erate uses frozen initial lengths; endpoint helpers match centered
axial final and tilt final settings. Source units box and flip no are explicit.

Twenty-eight independent 100-digit affine maps cover engineering references,
full/partial/no remapping and target endpoints. Eighteen native point/sphere/
body NVE/NVT/Langevin controls include pressure observation on/off. Three
deleted-input protocols check four interior/boundary locations each. All 254
complete physical checkpoint continuations are exact.

Five older deformation checkpoints were continued for three steps through
the previous installed wheel and current source. All available physical,
force, pressure/virial and cell arrays are byte-identical. Their verification
and outputs remain in legacy-continuation/.

Native uses the documented incremental actual-dt laws and continuous-unwrapped
coordinate convention. Source controls use primary-cell representatives with
no boundary crossings. Endpoint rates continue until the caller stops or
removes the control. CLI and full source/wheel results are recorded beside
these raw artifacts.

Maximum source errors are 8.882e-15 positions/cell, 2.429e-17 velocities,
5.829e-16 forces, 1.111e-15 energy, 3.470e-18 kinetic and 2.060e-18 pressure.
All independent affine maps matched their rounded 100-digit oracle exactly.

Source and installed-wheel suites passed all 2,245 tests in 388.630 s
and 386.141 s. Standard-library validation passed in 69.245 s with 718
NumPy-dependent skips. Nine deformation-focused tests, eleven historic
checkpoints, five prior-deformation comparisons, deleted-input CLI phase,
current cell/reference metadata, both examples, style and parent whitespace
checks passed.
