# Periodic cell oscillation validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.cell_oscillation --lmp build/reference-active/lmp \
  --out /tmp/cell-oscillation-reproduction
```

distinct-controls/results.json records the revision, executable hash and measured differences.
The 224 matched controls provide 2,912 actual source trajectory frames across
seven oscillation/volume choices, two geometries, remap x/none, all/selected
owners, free/Morse interactions and two timesteps. Full-precision source
inputs, outputs, native resolved inputs and checkpoints are retained.

Independent 100-digit sine/affine maps cover 84 configurations. An additional
range control retains a finite dimensional displacement when the sine alone
would underflow. Eighteen point/sphere/body NVE/NVT/Langevin controls include
pressure observation on/off; three deleted-input variable-dt protocols check
four interior/boundary checkpoints each. All 254 physical continuations are
exact. See the feature guide for source conventions and intentional numerical
range and continuous-unwrapped extensions.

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
