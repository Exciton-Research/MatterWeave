# Separate Drude center and internal baths

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.drude_baths --lmp /path/to/lmp --out /tmp/drude-baths
python3 -m unittest tests.test_drude_thermostat -v
```

[results.json](results.json) records 12 source drag controls, 252 frames,
independent analytic cooling and native/source thermal distributions.
The unchanged serial reference is revision
`06428256f980b63d014d81b9ad973a6141976a1b` with DRUDE. Deterministic
positions and velocities agree exactly; maximum force difference is
8.89e-16. Controls cover core/Drude/nonpolar groups, zero-force removal
and free/spring-bound pairs. Source setup skips initial drag; the benchmark
explicitly aligns that initial conservative force.

Free cooling uses duration `.04` and timesteps `.0002,.0001,.00005`.
Center/internal kinetic energies converge toward independent exponential
decays, with errors halving as expected for this force splitting.

The thermal run has 512 pairs plus 256 nonpolar centers, 1000 steps at
`.0005`, center target `.3` and internal target `.01`. Native measured
temperatures are `.298284/.0104536`; source values are `.287376/.0100849`.
Both reduced distributions meet five-standard-error variance/kurtosis
bounds. Random streams differ; thermal trajectories are not compared.
Source `compute temp/drude` agrees with the native kinetic partition of
source velocities within 5.69e-14. All 13 continuations are exact and
their NPZ files are included. [Equations and scope](../../../docs/drude-baths.md).
