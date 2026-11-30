# Polynomial cell deformation validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.cell_polynomial --lmp build/reference-active/lmp \
  --out /tmp/cell-polynomial-reproduction
```

distinct-controls/results.json records the revision, executable hash and measured differences.
The 224 matched configurations provide 2,912 actual source trajectory frames
across seven axial/shear/volume target choices, two initial geometries,
remap x/none, all/selected owners, free/Morse forces and two timesteps.
Source displacement variables are explicit polynomials in step*dt; rate
variables use their analytic derivatives. Source inputs, full-precision
outputs, resolved native inputs and checkpoints are retained.

Eighty-four independent 100-digit polynomial/affine maps check the physical
law. A range control retains a finite coefficient-times-time-squared
increment when time squared alone underflows. Unit checks also cover exact
cancellation of overflowing terms and the sixteen-power coefficient bound.
Eighteen native geometry/bath/observation controls and three deleted-input
variable-dt protocols provide 254 exact complete physical continuations.
See the feature guide for clock and coordinate conventions. Legacy model,
CLI and final package validations are archived beside the raw controls.

Use distinct-controls/results.json and its raw files as the final benchmark.
The root and corrected-implementation files preserve earlier probes whose
selectors duplicated one volume choice. Final selectors are unique; explicit
volume_axes records verify 160 unconstrained, 32 two-free-axis and 32
one-free-axis source controls. All 254 final continuations passed.

Final source and installed-wheel suites passed all 2,259 tests in
423.295 s and 438.389 s. The standard-library suite passed
in 71.903 s with 724 optional skips. Twenty-three deformation
tests, eleven historic checkpoints, five legacy physical continuations,
CLI round trips and current cell/volume/aspect observations passed.
The final shared wheel hash and path are in validation.json.
