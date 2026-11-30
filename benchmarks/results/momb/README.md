# MOMB pair validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.momb --lmp /path/to/lmp --out /tmp/momb-results
```

[Results](results.json) retain 71 matched source cases, 323 frames,
57 exact native continuations and two separate source audits. Raw data,
source decks, dumps, thermo and midpoint checkpoints are included.
No source energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 6.22e-15 |
| Force | 3.17e-15 |
| Potential energy | 2.56e-15 |
| Pressure tensor | 5.56e-17 |

Profiles cover full MOMB, Morse-only, dispersion-only, constant-Morse,
half-damping and broad-damping limits, explicit typed parameters/cutoffs,
fractional molecular weights, NVE/NVT/NPT and primitive self images.
Thirty-six additional native point/sphere/body controls span four baths
and three cutoff modes, all with exact continuation. Three NVE refinement
series have energy-drift ratios `3.99993` to `3.99998`.

Sixty-four independent 100-digit controls include strong damping and
extreme radius ratios; maximum relative error is `1.15e-13`. Tests check
Cartesian forces, all nine affine cell changes, inactive limits, source
imports, NumPy scalars, both JSON forms and continued staged runs after
original inputs are deleted.

The source energy-shift audit subtracts only the Morse cutoff energy.
Its predicted source-minus-native offset `-5.55023491924e-5` agrees within
`3.21e-17`; forces agree. The strong-damping audit retains source energy
zero and NaN force. Native energy `-1.42834191022e-101` and force
`8.21183237910e-99` agree with independent calculus within `2.46e-14`
relatively. Nonfinite source values are strings in JSON and remain
unchanged in the raw dumps.

See [equations, inputs and source differences](../../../docs/momb.md).
