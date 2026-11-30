# Linear-force-shift coefficient imports

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.linear_force_shift --lmp /path/to/lmp \
  --out /tmp/linear-force-shift-results
```

[Results](results.json) retain 32 source controls, 248 frames and 18 exact
native midpoint continuations. Dynamic folders retain the native import
JSON, source coefficient file, portable source `in.run`/data/dump, thermo
JSON and native checkpoint. Static controls retain their unchanged source
decks and dumps. No source code is changed.

Eighteen dynamics controls cover NVE/NVT/NPT, three LJ mixing rules, explicit
cross coefficients and fractional molecular weights. Twelve static controls
cover inner/core, nearest-interior and exact-cutoff distances. Two primitive
image controls compare native self-images with 125 source particles.
Thirty-six independent 80-digit checks verify the shifted law for every
explicit pair of types, including different per-pair cutoffs.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 5.56e-17 |
| Force | 8.78e-15 |
| Energy | 6.78e-15 |
| Kinetic energy | 1.22e-17 |
| Pressure component | 5.56e-16 |
| Cell vector | 0 |

Independent energy/force laws agree within `1.57e-15` scaled error.
All 18 native dynamic controls continue bitwise. Tests additionally cover
global cutoff fallbacks, incorrect cutoff-mode rejection, unchanged ordinary
Morse defaults, both JSON forms and source deletion before saved protocol
continuation. [Import conventions](../../../docs/linear-force-shift.md).
