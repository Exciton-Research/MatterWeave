# Stress observables in the precision study

The registered secondary stress analysis uses the same completed trajectories
and all sixteen parents. It changes the reported mechanical observable;
it does not unload a cell or generate new atomic configurations.

For simple xy shear, the configurational Cauchy response is the sum of the
four recorded microscopic components. The Green-strain response adds the
unstrained mean total normal pressure Pyy. For the recorded positive and
negative finite-shear branches, the second-Piola response adds the mean of
their total Pyy pressures to the Cauchy finite difference. Both corrections
are evaluated in GPa with the pressure sign convention used by LAMMPS.
The main precision protocol already declares these stress observables as
secondary outcomes. Their original derivation and manual/source references
remain in [the copper response guide](copper-response.md).

```bash
python -m benchmarks.copper_precision_stress --analysis build/copper-precision-analysis \
  --out build/copper-precision-stress.json
python -m unittest tests.test_copper_precision_stress -v
```

The output retains all five model/sampler/size conditions and all three
registered windows. For each it reports the four-corner Cauchy and Green
paths, the normal-pressure contribution, and, where signed-strain branches
exist, second-Piola paths and their paired residual against the Green
response. No signed-strain values are invented for universal-3 or NH.

Volume fractions are `(C-B)/(C-A)` for heating before dilation and
`(D-A)/(C-A)` for dilation before heating. The fractions, their difference,
and the shift on changing stress observable use joint parent covariance.
Cold AB and warm CD preparations remain independent even when their replica
indices coincide. Fractions are withheld when the denominator interval
includes zero; the remaining ratio intervals use an approximate delta
method and do not have calibrated coverage. The difference of fractions is
the interaction divided by the total thermal change, not a unique material
constant.

Every case-analysis hash is checked before aggregation. Complete cohorts
are required, and the published input report and generator are hashed.
The separate primary interaction and practical-margin classifications remain
those of the frozen main analysis. A pressure correction can alter a loaded
state's apparent interaction and its thermal partition; it cannot establish
a new electronic mechanism or agreement with real copper.
