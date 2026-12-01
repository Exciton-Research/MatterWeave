# Fixed independent fluid follow-up, N=108

Eight fresh replicas use the frozen protocol in `paper/confirmation-protocol.json`,
committed as `1a98c6b` before collection. There are 64 trajectories and 20,480
observations: eight equilibration and 32 production time units, timestep 0.002,
with observations every 0.1. Density is 0.2 and temperature 1.5. Both activation
schedules retain their fixed pilot states; no follow-up outcome changes them.

- `environment.json`: physical settings, runtime/source/protocol hashes and worker affinities.
- `samples.csv`: all cross-state energies and kinetic, pressure, structure and coordination observations.
- `structure.csv`: finite-N pair distributions for all replicas and states.
- `results.json`: primary paired BAR/MBAR estimates, correlations, overlap and replica uncertainty.
- `validation.json`: independent PyMBAR profiles, overlap, BAR and SciPy replica-interval checks.
- `summary.json`: prespecified structural thinning, nested prefixes and production-half diagnostics.

Seven-state F_ex/N = -0.217169 +/- 0.040908.
Eight-state F_ex/N = -0.306737 +/- 0.009609.
These are approximate pointwise 95% Student half-widths across eight replicas.
The primary variance-times-call-cost ratio is 0.063968, with paired
bootstrap interval [0.014820, 0.191349].

All replicas are retained. Fixed-schedule precision and estimator agreement do
not establish equilibration, calibrated coverage, absolute free-energy accuracy
or bulk behavior. See `docs/fluid-confirmation.md` for definitions, reproduction
commands and the relationship to the exploratory pilot.
