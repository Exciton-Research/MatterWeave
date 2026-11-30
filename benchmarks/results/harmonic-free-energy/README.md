# Harmonic sampling evidence

Reproduce with the arrays extra from the package root:

```sh
PYTHONPATH=. python3 -m benchmarks.harmonic_free_energy --out /tmp/mw-harmonic
```

`results.json` stores 48 BAOAB trajectories as sampled observations:
eight independent replicas, two endpoint stiffnesses and three timesteps.
The physical production duration is 120, burn-in is 20, and observation
spacing is one. Every trajectory contributes 120 observations. All 5,760
cross-state observation pairs are checked against the analytic energy law.
The file contains seeds, environment, runtime hashes, moments, estimator
results and replica-level intervals. Raw simulation phase files are not
needed to regenerate the analysis.

The [scientific guide](../../../docs/scientific-example.md) explains the
partition ratio, uncertainty calculation and observed limitations. The
coarsest-step TI and BAR pointwise intervals miss the exact answer; this result is
retained. Prefix changes and individual intervals are not proof of convergence
or coverage. This is an analytic sampling control, not a realistic material
application or a claim of general thermostat accuracy.
