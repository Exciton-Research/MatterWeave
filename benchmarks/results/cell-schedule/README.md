# Piecewise linear cell schedule validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.cell_schedule --lmp build/reference-active/lmp \
  --out /tmp/cell-schedule-reproduction
```

results.json records the revision, executable hash and measured differences.
The 224 distinct controls provide 2,912 actual source trajectory frames:
160 unconstrained, 32 two-free-axis and 32 one-free-axis cases. They span
axial/shear/mixed schedules, two initial cells, x/none remapping, all/selected
owners, free/Morse dynamics and two timesteps. Native and source schedules
cross interior knots and hold their final shape; source displacement/rate
variables use nested ternary expressions with explicit segment slopes.
Full-precision source inputs/outputs, resolved native inputs and checkpoints
are retained.

Eighty-four independent 100-digit affine maps and an extreme-range control
verify interpolation and geometry. Unit checks also verify stable held
geometry, bounded times/values and healthy targets after timestep jumps.
Eighteen point/sphere/body NVE/NVT/Langevin controls include pressure on/off;
three deleted-input variable-dt protocols check four interior/boundary
locations. All 254 complete physical continuations are exact.

Source and installed-wheel suites passed all 2,264 tests in 429.234 s and
425.056 s. Standard-library-only tests passed in 72.693 s with 726 optional
skips. Twenty-eight deformation tests, the five final schedule checks, eleven
historic checkpoints, five legacy physical continuations and source/wheel
CLI output/restart/current-cell checks passed. The wheel hash is recorded in
validation.json. Earlier implementation probes remain in build.
