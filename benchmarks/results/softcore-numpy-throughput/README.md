# Calibrated explicit NumPy soft-core timings

Completed single-host experiment: 60 operation cases, seven interleaved
trials per case, activations 0.25/0.7/1, and N=64/216/512/1728/4096.
Twenty-seven cases compare NumPy with the range-preserving reference model.
Larger cases time NumPy with independent selected-owner radial-force controls.
Activation-one integration also measures optimized ordinary-array LJ.

Each timed trial lasts at least 0.5 seconds. Integration replays identical
12-step segments, excluding and separately recording initialization. Output
serializes full frames to JSON in memory; disk latency is excluded.
Fixed-state force and force-plus-virial calls are separate operations.

`results.json` retains all trials, numerical controls, runtime hashes,
hardware/clock settings, CPU affinity, CPU times and the pre-run idle probe.
`validation.json` identifies the exact runtime/program commits and raw digest.
Rates, trial ranges and interpretation are in `docs/softcore-benchmarks.md`;
the Supporting Information contains the matched integration table.

Reproduce from the checkout after other local validation finishes:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.softcore_throughput --out build/softcore-throughput
python3 paper/generate_numpy_throughput.py --check
```

The summary generator checks this published record, not an arbitrary output
directory. To reproduce the exact historical runtime and benchmark program,
use the commits in `validation.json`. The idle probe cannot guarantee
host-wide quiet or constant clock frequency. Trial extrema are not confidence
intervals. Gains over rational reference arithmetic are not LAMMPS speedups
or long-production-trajectory performance claims.
