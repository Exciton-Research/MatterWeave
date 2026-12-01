# Pilot fluid overlap study

Seven activation states, two timesteps and eight independent replicas give
112 trajectories and 17,920 observations. This pilot identifies the weak
0.2--0.4 overlap interval; it is separate from the midpoint calculation.

`samples.csv` stores energies and kinetic/pressure/structural observations.
`environment.json` records runtime, seeds and model. `results.json` contains
BAR/MBAR, correlations, overlap and replica uncertainty. No exact interacting
free-energy accuracy is claimed.

Run `python3 -m benchmarks.fluid_free_energy --out build/fluid-pilot`.
See `docs/fluid-free-energy.md` and the neighboring `fluid-free-energy/`
record. Its paired coarse estimate can differ from this pilot estimate
because it fixes thinning to the refined analysis.
