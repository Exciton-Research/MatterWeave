# Native warm-state precision companion

This separately registered experiment directly tests the earlier native Mishin
C half-window uncertainty. The larger
[precision confirmation](copper-precision.md) supplies source-led size and
full microscopic interaction measurements. This companion supplies new
MatterWeave dynamics at the original 2-fs timestep and a matched source arm.
Neither registration nor passing implementation gates is a convergence result.

## Completed warm-state results

All 32 fixed-endpoint trajectories and their analyses are complete. Independent
verification checked 1,024,032 scalar rows, the saved configurations, native
terminal checkpoints and 27 statistical intervals. The new native half-window
comparison meets the original +/-0.2 GPa margin and 0.15 GPa halfwidth goal.

| Comparison | Mean (GPa) | Approximate pointwise 95% interval (GPa) |
| --- | ---: | ---: |
| Native late minus early | +0.005253 | [-0.100889, +0.111395] |
| Source late minus early | -0.036457 | [-0.122746, +0.049833] |
| Paired native minus source, primary window | +0.013859 | [-0.027512, +0.055230] |

Each interval uses sixteen independent reference-cell parents and t15
uncertainty. All three whole intervals lie inside the fixed margin. The
native primary response is 64.930244 GPa [64.898986, 64.961501]; the source
response is 64.916385 GPa [64.879312, 64.953457]. The primary window and
half-windows are defined below. All thirteen registered diagnostics are
retained, including inconclusive coarse-cadence comparisons.

These results address the new experiment's warm-window criterion. The older
eight-parent result remains an inconclusive historical observation. This
experiment does not establish exact canonical sampling or resolve the main
campaign's size and complete microscopic interaction comparisons. Those
source trajectories are now complete, with separate
[precision results](copper-precision-results.md). Their timestep and windows
differ, and their observations are not pooled with this companion.

The complete analysis is retained in
`build/copper-native-precision-analysis/analysis.json`, with the independent
receipt in `build/copper-native-precision-verification.json`. The
[evidence guide](copper-precision-evidence.md) describes publication checks,
the explicit public raw subset and the remaining locally retained raw data.

## Registered design and reproduction

All sixteen new Mishin 600-K NPT reference-cell parents from the main campaign
are reused. They are independent of the older eight-parent cohort, but they
are not sixteen additional independent parents across the main and companion
campaigns. The design was registered after their NPT preparation and before
any companion production trajectory. No parent is selected by its measured
lattice length or response.

Each parent starts one native and one source trajectory from the same freshly
generated C/N864 configuration and Maxwell velocities. Initial center momentum
is removed without rescaling. Both use Langevin damping 0.1 ps, zero net random
force, 3N-3 thermal degrees and 2-fs steps. The native path uses the existing
NumPy EAM evaluator with skin 0.3 A. Engine random-number streams differ;
sharing an integer seed does not make the stochastic trajectories identical.
This experiment is fresh preparation, rather than continuation of the old
native checkpoints.

All 32 trajectories end at 1600 ps. Their primary interval is [640,1600) ps;
the equal halves are [640,1120) and [1120,1600) ps. Scalar potential virials
are recorded every 0.05 ps and coordinates every 5 ps. Each full run has
32,001 scalar rows and 321 configurations; each primary interval has 19,200
scalar observations and 192 configurations. Counts within a run do not add
independent replicas. Registered production totals 25.6 ns per engine.

The primary comparisons are the native late-minus-early analytic response
and the paired native-minus-source primary response. The estimator includes
regular curvature, the cutoff-shell term and the population potential-virial
variance at the nominal 600-K target. All configurations receive energy,
potential-virial, component-closure and gauge checks. Energy/virial derivative
routes, source half-windows, scalar thermal statistics, component covariance
and fixed coarse-cadence diagnostics remain available.

Approximate pointwise t15 intervals retain the covariance of each reference-cell
parent's branches, components and windows. The original +/-0.2 GPa margin and
0.15 GPa interval-halfwidth goal are fixed. An interval containing zero alone
does not establish agreement. A whole interval inside the margin supports the
registered comparison; one wholly outside resolves a material difference;
other intervals remain inconclusive. All failures and outcomes are retained,
without an outcome-dependent extension or a preferred window.

The planning estimate projects the old native half-window interval halfwidth
of approximately 0.2365 GPa to approximately 0.1066 GPa by doubling the half-window
length and parent count. Inverse-square-root scaling is an assumption for
planning, rather than a guaranteed power or equilibration claim.

The gates check exact observed native Langevin continuation from step 37 to
80, including positions, velocities, forces, pressure and energy, and source
initial fields at 2 fs. Gates are excluded from inference. LAMMPS and native
Langevin random streams are not compared as matched stochastic traces.
Numerical conventions follow the existing
[NumPy EAM and conserved-momentum guide](eam-numpy.md), the LAMMPS
`fix_langevin` manual and `src/fix_langevin.cpp`, and the saved source units.
Native checkpoints retain the native integration phase; retaining a LAMMPS
restart here does not assert identical stochastic continuation across engines.

From the nested benchmark checkout with the registered source executable:

```bash
python -m unittest tests.test_copper_native_precision -v
python -m benchmarks.copper_native_precision gate \
  --out build/copper-native-precision-gates --lmp /path/to/registered/lmp
python -m benchmarks.copper_native_precision collect \
  --out build/copper-native-precision --lmp /path/to/registered/lmp \
  --gates build/copper-native-precision-gates/results.json --workers 16
python -m benchmarks.copper_native_precision_analysis \
  --data build/copper-native-precision --out build/copper-native-precision-analysis \
  --workers 2 --watch
```

Commit the complete protocol and programs before production. Collection pins
the main cohort, every reused parent receipt, native runtime, helpers and
reference executable. Explicit resume requires identical inputs and verifies
completed files; interrupted partial cases are retained rather than silently
overwritten. This condition does not establish native 1-fs sampling, a native
four-corner interaction, exact canonical statistics or a thermodynamic-limit
response. The main source-led campaign and the earlier observations remain
unchanged.
