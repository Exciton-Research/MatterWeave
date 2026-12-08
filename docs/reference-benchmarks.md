# Longer reference-kernel measurements

These are single-host wall times for matched activation-one LJ and CHARMM
limits, with 12 integration steps per trial and five repetitions. A warm-up
precedes timing. The hardware is `12th Gen Intel(R) Core(TM) i9-12900K`,
CPU affinity `[0]`, Python 3.14.4, NumPy 2.5.5.
BLAS and OpenMP each use one thread. Both runs use the same seed, lattice,
coefficients, cutoff conventions and timestep. The baseline already contains
the original audit corrections; this comparison measures the subsequent
neighbor-cutoff optimization.

## Integration throughput

| Family | N | Baseline, no pressure (steps/s) | Optimized, no pressure | Baseline, pressure | Optimized, pressure [trial range] | Pressure speedup | Ordinary array, pressure |
|---|---|---|---|---|---|---|---|
| LJ | 64 | 17.739 | 18.891 | 14.160 | 15.076 [7.969, 15.208] | 1.06x | 9513.4 |
| CHARMM | 64 | 12.560 | 12.937 | 10.675 | 10.884 [6.776, 11.116] | 1.02x | 1640.8 |
| LJ | 216 | 3.816 | 4.547 | 3.220 | 3.705 [3.652, 3.736] | 1.15x | 4387.5 |
| CHARMM | 216 | 2.939 | 3.284 | 2.558 | 2.760 [2.734, 2.829] | 1.08x | 977.8 |
| LJ | 512 | 1.591 | 1.860 | 1.348 | 1.535 [1.502, 1.564] | 1.14x | 2210.0 |
| CHARMM | 512 | 1.221 | 1.404 | 1.074 | 1.214 [1.212, 1.217] | 1.13x | 430.8 |

Rates use the median elapsed time. Brackets span the minimum and maximum
observed trial rates; they are not confidence intervals. Ordinary array
paths are separate controls and remain substantially faster.

## Separate optimized costs

| Family | N | Reference force call (ms) | Reference force + virial (ms) | Pressure initialization (ms) | Pressure + output per step (ms) | Serialization only per frame (ms) |
|---|---|---|---|---|---|---|
| LJ | 64 | 45.490 | 57.836 | 58.167 | 66.828 | 0.149 |
| CHARMM | 64 | 70.029 | 81.478 | 81.640 | 91.840 | 0.147 |
| LJ | 216 | 202.736 | 243.483 | 243.847 | 272.530 | 0.474 |
| CHARMM | 216 | 282.283 | 327.977 | 328.444 | 358.206 | 0.474 |
| LJ | 512 | 495.006 | 592.845 | 593.017 | 658.189 | 1.181 |
| CHARMM | 512 | 667.818 | 769.970 | 772.681 | 828.742 | 1.174 |

Reference calls evaluate a fixed state and rebuild neighbors; they are
not isolated array-kernel timings. Initialization includes the initial
force evaluation. Integration timings exclude initialization and include
normal neighbor management. Output serializes full position, velocity,
force, energy and pressure records to JSON in memory; it excludes disk
latency. Serialization-only timing uses one already computed frame.
Differences between pressure or output totals are noisy increments, not
independently measured pressure/output kernel costs.

The programs validate matched trajectories before timing. All raw trial
times, absolute errors and 308 runtime module hashes are retained in the
[baseline](../benchmarks/results/reference-throughput/reference.json) and
[optimized report](../benchmarks/results/reference-throughput/results.json).
The [verification record](../benchmarks/results/reference-throughput/validation.json)
includes exact continuations, test results and refreshed LAMMPS comparisons.

Runs used one CPU on one host, with the baseline run followed by the
optimized run. Other local validation processes were active. Five trials
and this ordering do not eliminate host load, thermal or clock drift.
Nonunit activation, longer physical trajectories, image multiplicity and
other force fields require separate measurements. These results do not
establish a speed comparison with LAMMPS.

Reproduce with the arrays extra:

```sh
PYTHONPATH=. python3 -m benchmarks.reference_throughput --out /tmp/mw-throughput
```

To time an installed baseline, run the same script by absolute path from
outside the checkout with `PYTHONPATH` pointing to that installation and
its NumPy dependency. Regenerate this summary with
`python ../../papers/generate_throughput.py --historical-snapshot`.
