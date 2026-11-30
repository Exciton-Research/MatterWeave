# Charge and radius expression validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with LEPTON,
MOLECULE for bonded exclusions and ASPHERE for sphere thermostat controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.particle_expressions --lmp /path/to/lmp \
  --out /tmp/particle-expression-results
```

[Results](results.json) retain 34 controls, 546 source frames and 52
exact continuations. Source directories include portable `in.run`, complete
particle/coefficient data and dumps. Dynamics directories also retain
thermodynamic JSON and native midpoint checkpoints. No source code is changed.

Twenty-four charge trajectories cover uniform/typed tables, dielectric
one/two, unweighted/fractional molecular weights and NVE/NVT/NPT.
Six sphere trajectories cover uniform/typed tables and NVE/NVT/NPT with
source sphere integration and thermostat styles. Initial spins are zero;
native nonzero-spin and ellipsoid restarts are separately tested. Two tilted
controls and two primitive-cell comparisons complete the source checks.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 8.33e-17 |
| Force | 3.89e-15 |
| Potential energy | 5.33e-15 |
| Kinetic energy | 1.74e-17 |
| Pressure component | 5.56e-17 |
| Cell vector | 1.78e-15 |

Each primitive-cell comparison uses one native particle and 64 explicit
source particles. Thirty-six independent closed-form pair checks cover
charge scaling, an additional charge-independent term, actual particle
radii and all three native cutoff modes. Maximum difference is `5.56e-17`.
NVE refinement ratios range from `3.99931` to `4.00010`. All 32 source
trajectories and 20 additional native bath/geometry controls continue exactly.

Source coefficient files are compacted because source data tokenization
differs from command-line quoted whitespace. Native import accepts quoted
spaces and embeds imported formulas into protocol checkpoints.

[Equations, units, weights, scope and source conventions](../../../docs/particle-expressions.md).
