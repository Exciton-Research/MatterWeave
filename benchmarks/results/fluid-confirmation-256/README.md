# Fixed independent fluid follow-up, N=256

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

Seven-state F_ex/N = -0.122058 +/- 0.027320.
Eight-state F_ex/N = -0.276358 +/- 0.012519.
These are approximate pointwise 95% Student half-widths across eight replicas.
The primary variance-times-call-cost ratio is 0.243418, with paired
bootstrap interval [0.030243, 0.765237].

All replicas are retained. Fixed-schedule precision and estimator agreement do
not establish equilibration, calibrated coverage, absolute free-energy accuracy
or bulk behavior. See `docs/fluid-confirmation.md` for definitions, reproduction
commands and the relationship to the exploratory pilot.

The default PyMBAR check has eight coarse-protocol mismatches at the fixed
tolerance; all refined comparisons pass. The record retains both BAR and
reference-initialized diagnostics, original energies, logarithmic cut-flow
balances and solver warnings. The source count-flow imbalance is at most
3.7e-11; the default independent imbalance reaches 74.4 in log units.
Reference initialization is a consistency diagnostic, not independent
confirmation. The structural-thinning cost-ratio interval includes one.
