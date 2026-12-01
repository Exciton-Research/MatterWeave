# Paired midpoint fluid study

Activation 0.3 tests the pilot's weak 0.2--0.4 interval. Eight states, two
timesteps and eight replicas give 128 trajectories and 20,480 observations.
All 179,200 values in retained pilot observations match exactly.

`samples.csv` contains cross-state energies and kinetic/pressure observations;
`structure.csv` gives 50-bin pair distributions for each trajectory.
`environment.json` records settings, seeds, runtime digests, endpoint controls
and the matched-pilot proof. `results.json` includes paired seven-state
controls with fixed common sample strides, zero-sample midpoint controls,
MBAR/BAR, overlap, prefix sensitivity and independent-replica uncertainty.

At timestep 0.002, refined F_ex/N = -0.2930 +/- 0.0314 (approximate pointwise
95% Student interval). The variance-times-evaluator-call-cost ratio is
0.308 with paired bootstrap interval [0.138, 0.642]. This exploratory finite
system study measures precision, not absolute free-energy accuracy.

Reproduce after the pilot:

```sh
python3 -m benchmarks.fluid_free_energy --refine \
  --pilot build/fluid-pilot --out build/fluid-refined
```

Model, controls, uncertainty definitions and limits: `docs/fluid-free-energy.md`.
Scientific manuscript: `paper/README.md`.
