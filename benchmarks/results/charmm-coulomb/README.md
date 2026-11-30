# CHARMM switched-charge validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charmm_coulomb --lmp /path/to/lmp \
  --out /tmp/charmm-charge-results
```

[Results](results.json) retain 66 matched source controls, 642 source frames
and 68 exact continuations. Source folders contain portable `in.run`, full
molecular/charge data and dumps. Dynamic folders retain thermo JSON and
native midpoint checkpoints. Two energy-derivative audits have three
unchanged source decks each, separately from the matched controls.

Twenty-four charge-only trajectories cover explicit/implicit forms, two
dielectrics, independent Coulomb molecular weights and NVE/NVT/NPT. Twelve
CHARMM compositions include original LJ switching, weighted torsions,
LJ14/charge14 terms and different LJ/charge switching intervals. Twenty-eight
static cases cover inner-zero kernels and switch/cutoff edges. Two image
controls compare primitive cells with 64 source particles.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.89e-15 |
| Velocity | 3.34e-16 |
| Force | 1.69e-14 |
| Independently corrected energy | 4.89e-15 |
| Kinetic energy | 1.88e-16 |
| Pressure component | 1.74e-17 |
| Cell vector | 0 |

Raw source energy offsets reach `.7442406174`. Explicit charge forces use
`S/r^2` while source energy uses `S/r`; native energy integrates that actual
force. Implicit pair energy/force are consistent, but its source torsion
reports twice the charge14 energy implied by its force. Native charge14
energy is `qi*qj/(2*dielectric*r^2)` times the torsional weight. Independent
integrals/half-energy corrections are stored for every matched frame.

The `audit-explicit-switch-energy` source force `-.011866516` differs from
its energy derivative `-.055677403`; native force/energy differentiation
agrees within `2.35e-13`. The `audit-implicit-14-energy` source force
`-.042045510` is half its energy derivative `-.084091020`; native half-energy
differentiation agrees within `2.75e-12`. Raw source forces/energies and
perturbed decks remain intact. No source code is changed.

Forty independent 80-digit checks, including narrow switching windows,
agree within `4.29e-16` scaled error. NVE refinement ratios range from
`3.9997772` to `4.0001084`. All 36 source trajectories and 32 native controls
continue exactly. Native controls include point/sphere/body dynamics and
TIP4P projection under NVE/NVT/NPT/Langevin. Tests add all Cartesian/nine
affine work, live charges, translated exclusions and deleted-file imports.
Ordinary CHARMM results retain bitwise old/new installed-package regression.

[Kernels, conservative energy and composition conventions](../../../docs/charmm-coulomb.md).
