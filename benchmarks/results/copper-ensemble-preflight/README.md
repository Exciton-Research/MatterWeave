# Independent derivative implementation preflight

`results.json` retains all 72 static configurations from the earlier
`../copper-response/` source oracle, evaluated through the new derivative
implementation. It retains five energy/virial increments, five analytic
cutoff-shell estimates, all individual outcomes, original input hashes,
source energies/virials, tolerances and software fingerprints. This is a
preflight on existing data, not new independent material replication.

The largest native/source discrepancies at increment 0.0001 are 5.69e-11 eV
for central energy, 3.66e-13 eV for its conjugate virial derivative,
0.000212 GPa for energy curvature and 8.17e-11 GPa for virial curvature.
All 72 configurations pass the fixed 1e-7-eV and 0.02-GPa gates. No static
configuration or unfavorable increment is omitted.

The new energy route differences individual embedding and pair energy terms
and accumulates them in extended precision; bulk-total energy differences
are also retained. The virial route differences the conjugate first energy
derivative. The analytic regular derivative is supplemented by a negative
cutoff-shell contribution when the original energy is continuous but the
inside-cutoff force does not vanish. The original force field is unchanged.
Agreement of these static implementations is distinct from ensemble
convergence, which is tested in the fresh registered cohort.

From the engine root, run:

```bash
python -m benchmarks.copper_ensemble_preflight --out build/independent-curvature-preflight
```

Use the recorded
NumPy environment, original response archive and identified potential files.
Use a fresh output directory. This reuses retained source observations and
does not run dynamics. The relevant physical conventions and the prospective
experiment are described in `docs/copper-ensemble.md`.
