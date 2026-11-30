# Time-correlation and transport validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.time_correlations \
  --lmp /path/to/lmp --out benchmarks/results/time-correlations
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/time-correlations.md).

[results.json](results.json) retains 1062 matched controls and 4248 sampled
source outputs, seven separate audits, forty independent checks and twelve
exact native ensemble continuations. The 5130 retained raw thermo outputs
also include 882 initial outputs before any start-delayed samples; those
empty outputs are excluded from matched statistics. Largest error divided
by max(1,abs(native)) is 3.952e-15 across lag times, counts, correlations,
trapezoidal integrals and conductivity scaling.

The matrix covers all seven named pair selections, one through four
columns, constant/ramp/oscillating signals, signed prefactors, two sampling
intervals, one/four lag rows, both one/running windows and delayed start.
Window-one controls include the previous output endpoint, matching source
reset behavior. Empty fix-group controls verify that input global values
rather than the fix's group determine correlations. Actual header pair
labels are checked against native zero-based pair metadata. Warm-up lag
rows have source-matching zero counts/values; integration is compared only
when every lag has measured sample pairs.

Raw input decks, screens, limited-precision source correlation files,
full-precision source global arrays, and native samples/results remain
available. Source table values are compared through thermo format %.17g,
rather than the file's %g formatting. Source integral variables use trap
on each correlation column times Nevery. Synthetic source time units are
simulation-step units; native trajectory continuation uses physical dt.
Two/three-dimensional transport checks exercise extensive current and
already-normalized flux conventions with explicit T, V, kB and conversion.

Thirty-six 100-digit correlation checks have largest absolute error
1.111e-16, with independently checked trapezoidal integration. Closed
constant-current diagonal conductivities are (.125,.5,1.125), isotropic
7/12; the planar counterpart is .3125. A finite-ramp correlation matches
its closed polynomial sum within 1.456e-16 scaled error. Conductivity
scaled before an unrepresentable raw integral and temperature square
matches the 100-digit result within 2.221e-16 relative error.

Separate audits retain source raw-product overflow/underflow, accumulated
sum overflow, prefactor multiplication overflow before count division,
signed-product cancellation loss, and conductivity loss from forming T*T.
Native normalized/scaled results remain finite. The seventh audit retains
the constructor rejecting Nrepeat=3, Nevery=1, Nfreq=2, despite its manual's
weaker stated condition; native batch analysis has no output scheduler.
Nonfinite source JSON entries are strings. with-integrals files in the
signed-product audit preserve an earlier source query rejected when its
NaN correlation reached a trap variable; final range audits query raw
source arrays directly, except for the finite-integral transport audit.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories recompute
physical LJ/angular particle fields and heat currents. Retaining four
prefix samples and appending the restored tail exactly reproduces samples,
centered correlations, cumulative integrals and conductivity. These are
reproducibility checks, not claims of a converged conductivity from nine
frames. The trajectory checkpoint does not store a separate correlation
accumulator; the retained prefix is explicit in the archive.
