# Berendsen pressure-coupling validation

Reproduce from the package root with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.berendsen_pressure --lmp build/reference-active/lmp \
  --out /tmp/berendsen-pressure-reproduction
```

results.json records the source revision and executable hash. Source inputs,
full-precision dumps/thermo, native inputs and complete checkpoints are kept.

The 192 matched configurations provide 2,496 trajectory frames. They cross
six coupled/independent/selected axis modes, constant/ramped pressure,
free/Morse dynamics, full/partial dilation, two moduli and two timesteps.
Maximum errors: 6.218e-15 positions, 2.776e-17 velocities, 3.539e-16 force,
8.882e-16 energy, 3.470e-18 kinetic energy, 8.882e-15 cell and 1.410e-18 pressure.
Interacting controls explicitly verify that cached energy differs from a
fresh post-remap evaluation, guarding the source end-step force phase.

Twenty independent 100-digit pressure/remapping controls cover coupled axes
and full/partial origin shifts. A separate 500-digit limit retains a finite
inactive-origin displacement when pressure/dilation intermediates round away.
Eighteen native point/sphere/body NVE/NVT/Langevin controls include observation
on/off. Three deleted-input protocols check four interior/boundary locations
each. All 222 complete physical checkpoint continuations are exact.

Two actual one-owner source audits isolate default scalar-temperature DOF.
With the default three extra DOF, source scalar kinetic pressure is zero and
its cell does not change; native mechanical pressure changes the length by
4.8611087475e-6. Setting the fix's temperature compute extra/dof to zero gives
source cell change 4.8611087493e-6, matching native within 1.777e-15. These
conventions are recorded outside the ordinary multi-owner agreement gates.

CLI and package-wide results are recorded beside the raw artifacts.

Source trajectory agreement controls use primary-cell initial representatives
without boundary crossings. A separate translated-inactive-owner audit
records the image convention: source reconstructs its existing image counter
with the resized length, whereas native keeps continuous unwrapped inactive
coordinates. For one initial x image, the source/native coordinate difference
is exactly the length change within floating precision. This is outside the
ordinary primary-cell comparison gates.

Source and installed-wheel suites passed all 2,236 tests in 408.319 s
and 408.154 s. Standard-library validation passed in 72.501 s with 715
NumPy-dependent skips. The focused suite passed 33 tests; eleven historic
checkpoints, deleted-input CLI continuation, current box/volume/density,
both examples, style and parent whitespace checks passed.
