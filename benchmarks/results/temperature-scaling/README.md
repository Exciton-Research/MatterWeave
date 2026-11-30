# Temperature rescaling validation archive

Reproduce with NumPy and serial LAMMPS containing ASPHERE, MOLECULE and RIGID:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.temperature_scaling \
  --lmp /path/to/lmp --out benchmarks/results/temperature-scaling
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source differences](../../../docs/temperature-scaling.md).

[results.json](results.json) retains 964 matched controls, 1928 static
source frames, two separate source audits, fifty independent checks and
twelve exact native continuations. Each control measures run zero before
and after one velocity scale command. Raw data, decks, screens, kinetic
measurements, before/after velocity and spin dumps, and full native
rescaling records remain available.
The largest velocity difference is 3.220e-15 and the largest kinetic
error divided by max(1,abs(native)) is 5.330e-15. Independent velocities
agree with their 100-digit equations within 8.89e-16.

Controls cover laboratory, COM, partial-xz, partial-y and ramp measurements,
default/zero extra degrees, zero and three positive targets, unequal masses,
groups, skew/unwrapped coordinates and point/sphere/body/mixed particles.
Source bias yes explicitly preserves COM/ramp fields and excluded
components. Four actual source SHAKE controls verify constraint degrees.
Finite-particle spin dumps are unchanged through source rescaling.

Independent literal 100-digit equations combine selected groups, prescribed
velocity bias, COM subtraction and partial components. Extreme ratio checks
avoid constructing 1e400 or 1e-400 before taking a square root. Corresponding
source audits retain infinity or zero temperature, while native obtains
finite factors 1e200/1e-200 and the requested temperatures 2e200/2e-200.
Nonfinite raw output is untouched; JSON representations encode its values
as strings. Audits do not enter matched finite-control errors.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations produce identical
rescaled snapshots, factors and kinetic diagnostics after midpoint restart.
These checks rescale saved snapshots and do not install a thermostat into
the integrated trajectory.
