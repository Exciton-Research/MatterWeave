# Prescribed cell deformation validation

Reproduce from the package root with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.cell_deformation --lmp build/reference-active/lmp \
  --out /tmp/cell-deformation-reproduction
```

results.json records the source revision and executable hash. Source inputs,
full-precision dumps/thermo, native inputs and complete checkpoints are kept.

The 256 matched cases provide 3,328 trajectory frames. They cross eight
axial/shear/mixed velocity or true-rate controls, two initial cell geometries,
x/none remapping, all/selected owners, free/Morse dynamics and two timesteps.
Source uses units box and flip no, with primary-cell initial representatives
and no boundary crossings. Native retains continuous unwrapped coordinates;
source image-counter reconstruction is outside these agreement gates.

Thirty-two independent 100-digit affine maps cover full/partial/no remapping.
A dimensional true-rate limit retains a finite origin shift despite the
standalone rate product and displayed cell increment rounding away.
Eighteen native point/sphere/body NVE/NVT/Langevin controls include pressure
observation on/off. Three deleted-input protocols check four interior/boundary
locations each. All 286 complete physical checkpoint continuations are exact.

Cached integration energy/force are retained after remapping. Shear/length
metadata and complete bodies are checked during continuation. Constant-rate
incremental native updates follow the actual dt of each step; source's
elapsed-time/reference-cell expression can have slightly different rounding.
CLI and package-wide results are recorded beside the raw artifacts.

Maximum source errors are 9.770e-15 positions, 2.776e-17 velocities,
4.997e-16 force, 6.662e-16 energy, 2.603e-18 kinetic, 1.066e-14 cell and
2.169e-18 pressure. Independent geometry maps matched their rounded
100-digit oracles exactly. Source and installed-wheel suites passed all
2,241 tests in 384.497 s and 382.686 s. Standard-library validation passed
in 70.853 s with 717 NumPy-dependent skips. Five focused tests, eleven
historic checkpoints, deleted-input CLI continuation, current cell/volume/
density, both examples, style and parent whitespace checks passed.
