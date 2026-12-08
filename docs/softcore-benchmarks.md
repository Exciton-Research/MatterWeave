# Calibrated NumPy soft-core LJ measurements

The explicit NumPy and unchanged range-preserving reference models use
the same initial states, parameters and short integration segments.
Seven trials interleave implementations in a seeded random order.
Each timed trial runs for at least 0.5 seconds; initialization is
excluded and recorded separately. The three activations are 0.25, 0.7 and 1.

Hardware: `12th Gen Intel(R) Core(TM) i9-12900K`; selected CPU 1, sampled background utilization 0.0%.
Python 3.14.4, NumPy 2.5.5; BLAS and OpenMP each use one thread.
Process CPU/wall fractions across trials: median 1.000, range [0.997, 1.000].
The idle probe samples one half-second before timing. Affinity, clock
settings, load, CPU time and raw trials are retained; host-wide quiet
and absence of frequency drift are not guaranteed.

## Matched integration with pressure

| N | Activation | Reference steps/s | NumPy steps/s [trial range] | Paired speedup | Ordinary array steps/s |
|---|---|---|---|---|---|
| 64 | 0.25 | 14.49 | 1589.4 [1583.7, 1609.2] | 109.8x | - |
| 64 | 0.70 | 13.67 | 1594.2 [1566.5, 1609.2] | 115.9x | - |
| 64 | 1.00 | 15.26 | 1592.3 [1579.6, 1616.7] | 103.8x | 9630.3 |
| 216 | 0.25 | 3.63 | 365.8 [361.8, 368.2] | 100.5x | - |
| 216 | 0.70 | 3.48 | 360.9 [358.8, 366.7] | 103.9x | - |
| 216 | 1.00 | 3.80 | 356.5 [343.7, 363.6] | 94.5x | 4469.0 |
| 512 | 0.25 | 1.52 | 164.9 [163.0, 167.5] | 108.5x | - |
| 512 | 0.70 | 1.45 | 165.8 [160.7, 169.1] | 114.6x | - |
| 512 | 1.00 | 1.57 | 166.0 [158.4, 167.9] | 104.8x | 2214.6 |

Rates are medians of seven trial rates. Ranges are extrema, not confidence
intervals. Speedup is the median paired ratio. The ordinary-array control
exists only at activation one, using the same LJ energy-shift convention.
The large gain against rational reference arithmetic does not imply a
gain against optimized ordinary LJ or LAMMPS.

## Larger NumPy-only cases

| N | Activation | Integration steps/s [trial range] | With JSON output |
|---|---|---|---|
| 1728 | 0.25 | 47.7 [46.5, 48.0] | 39.0 |
| 1728 | 0.70 | 48.7 [47.7, 49.1] | 38.4 |
| 1728 | 1.00 | 47.7 [47.3, 48.7] | 38.6 |
| 4096 | 0.25 | 20.9 [20.6, 21.0] | 16.2 |
| 4096 | 0.70 | 21.0 [20.9, 21.4] | 16.8 |
| 4096 | 1.00 | 20.5 [20.3, 20.8] | 16.4 |

Large-system validation independently sums reference radial forces for
three selected owners and all their neighbors; full reference timing is
not performed there. The smaller cases check full energy, forces and
virial before timing. Separate fixed-state force and force-plus-virial
rates, initialization and serialization-only costs are in the raw report.

## Reproduce and interpret

Finish other local validation runs first, then use the arrays extra:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.softcore_throughput --out build/softcore-throughput
```

The jittered lattice seed is 42, spacing 1.3, epsilon 0.2, sigma 1.1,
cutoff 2.5 with energy shift, and timestep 0.0002. Integration replays
12-step batches of identical initial conditions to meet the duration
target. These timings do not assess long-trajectory stability or speed.
Output encodes full frame JSON in memory; disk latency is excluded.
Pressure/output differences are noisy increments, not isolated kernel costs.

The Linux idle probe binds to the least-busy allowed CPU and rejects a
sample above 10% background use. Other hosts require an explicit
`--allow-unmeasured-idle` limitation; such a run does not reproduce this
recorded idle measurement. `--smoke` is only an execution check.

Raw measurements: [results.json](../benchmarks/results/softcore-numpy-throughput/results.json).
Regenerate with `python3 ../../papers/generate_numpy_throughput.py`.
Use `--historical-snapshot` in a Git checkout after runtime changes.
