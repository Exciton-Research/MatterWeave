# Longer matched-limit reference measurements

`reference.json` measures the already-corrected audit runtime at commit
`325212f1bc0cf823bf9f92ebb189d7e457ef6697`. `results.json` measures the neighbor-cutoff optimization at the
final runtime commit recorded in `validation.json`. All 308 runtime module hashes identify each implementation exactly;
the complete commits and benchmark program hash are in `validation.json`.

Both runs use the same benchmark program, 64/216/512 particles, 12 steps per
integration trial, five repetitions and three reference force calls per trial.
The i9-12900K CPU model, affinity, thread settings and Python/NumPy versions are
recorded. Each matched ordinary/soft-core trajectory is checked before timing.
Initialization, fixed-state reference calls, integration with and without
pressure, JSON output and serialization-only work have separate timers.

Reproduce with the arrays extra from the package root:

```sh
PYTHONPATH=. python3 -m benchmarks.reference_throughput --out /tmp/mw-throughput
```

To time the baseline, install its recorded commit in a separate environment,
run the same script by absolute path from outside the checkout, and set
`PYTHONPATH` to that installation and NumPy. Verify the runtime hashes in the
result. The original baseline was independently installed from the audited
wheel, rather than simulated by a mode switch in the new code.

`validation.json` includes three complete passing source/wheel test settings,
80 byte-identical physical continuations and 511 compared blocks, refreshed
80-control LAMMPS comparisons and 48 independent partition controls, plus
profiling diagnostics. Binary profiles and per-case phase files remain local
reproducible output.

See the [generated timing guide](../../../docs/reference-benchmarks.md) for
tables and limits. These are wall times from one host, with baseline and
optimized runs performed sequentially while other validation processes were
active. Trial ranges are not confidence intervals. Output excludes disk
latency, and no LAMMPS throughput comparison is made.

`timings.json` preserves the rejected bounded-force experiment and a focused
comparison that exposed its symmetric-state retry cost. Those measurements
do not describe the final runtime. Exact rational force sums are retained.

For profiling, use `python -m cProfile -o /tmp/mw.prof -m
benchmarks.reference_throughput --out /tmp/mw-profile --sides 6 --steps 3
--repeats 1`. Profiling changes elapsed times; use the unprofiled reports
for throughput.
