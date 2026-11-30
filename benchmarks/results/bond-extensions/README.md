# Extended bond validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with EXTRA-MOLECULE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bond_extensions --lmp /path/to/lmp \
  --out /tmp/bond-extension-results
```

[Results](results.json) retain 55 source controls, 535 frames and
90 exact continuations. Every source directory has a portable `in.run`,
complete molecular coefficient data, dump, thermodynamic JSON and
independent energy offsets. Dynamics directories also contain native
midpoint checkpoints. Copied decks run independently. No source code
is changed.

The five laws are FENE/nm, nonlinear, harmonic/shift,
harmonic/shift/cut and Gaussian. Controls include five static lengths
per law, imported source coefficients, both FENE exponent orders,
single/multiple Gaussians and NVE/NVT/NPT. FENE core activation and
shifted-harmonic cutoff crossings are tested in all three ensembles.

The source FENE/nm core omits `+E0`, while native adds it for continuous
energy. Each recorded source correction is `E0` times the number of
active repulsive cores. Crossing controls change that count from one
to two. Raw source energies remain archived; native/source equality
is claimed only after this documented offset.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.33e-15 |
| Velocity | 2.57e-16 |
| Force | 1.78e-13 |
| Corrected potential energy | 1.64e-14 |
| Kinetic energy | 2.78e-17 |
| Pressure component | 3.34e-16 |
| Cell vector | 0 |

Fifteen independent radial energy/force checks agree within `2.17e-15`
scaled error. Six 90-digit core references include nearly equal powers
and distances within `1e-12` of the minimum; relative error is below
`3.32e-16`. A single Gaussian's analytic far tail at distance `50`
gives energy `6002.60269468502` and force `-245`, with zero energy
error and force error `2.85e-14` despite direct-exponential underflow.

NVE refinement ratios range from `4.0000066` to `4.0002192`. All 30
source trajectories and 60 further point/sphere/ellipsoid bath controls
continue exactly. Permanent tests check Cartesian/nine affine work,
smooth origins, physical-domain rejection, molecular image shifts,
arbitrary IDs/order and deleted-file protocol continuation.

[Equations, source differences, Gaussian units and import](../../../docs/bond-extensions.md).
