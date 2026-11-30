# MDF tapered pair validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mdf_pairs --lmp /path/to/lmp --out /tmp/mdf-pairs-results
```

[Results](results.json) retain 66 matched source cases, 426 frames and
66 exact native continuations. Raw data, input decks, dumps, thermo and
midpoint checkpoints are included. No source energy, force or pressure
correction is applied.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Force | 5.49e-14 |
| Potential energy | 5.33e-15 |
| Pressure tensor | 8.22e-17 |

Profiles cover `lj/mdf`, `lennard/mdf` and `buck/mdf`, signed A/B and
Buckingham strengths, explicit pair cutoffs, taper-interval scans,
geometric/arithmetic/sixth-power LJ mixing, fractional molecular weights,
ignored source energy shifts, NVE/NVT/NPT and primitive image cells.
Thirty-six additional native point/sphere/body controls across four baths
have exact continuation. Three NVE refinement series have energy-drift
ratios `3.9996` to `4.0000`.

Sixty-five independent 100-digit energy/derivative controls cover both
boundaries and the last representable distance inside the cutoff; maximum
relative error is `2.14e-14`. Tests check Cartesian forces, all nine cell
deformations, inactive cores, degenerate tapers, source imports, explicit
unlike overrides, NumPy scalars, both JSON forms and continued staged
runs after original files are deleted.

See [equations, parameters and conventions](../../../docs/mdf-pairs.md).
