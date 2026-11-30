# Steepest-descent minimization validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.steepest_descent \
  --lmp /path/to/lmp --out benchmarks/results/steepest-descent
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and references](../../../docs/steepest-descent.md).

[results.json](results.json) retains 351 matched final minima, all 11208
reported source states, forty-one independent checks and one exact native
protocol continuation. Both implementations use steepest-descent search
directions. Native/source line searches differ, so only final states count
as matched frames. The matrix covers static zero/NULL force masks,
zero-offset group means, line/plane directions, orthogonal/skew/unwrapped
geometry, whole/subset/empty groups, three uniform spring stiffnesses and
unequal stiffnesses. Inputs, reference data, full source minimization
screens/final dumps and native results with analytic targets are retained.

All native controls meet the requested 1e-10 restricted-force tolerance.
Largest native position error against analytic constrained wells is
3.886e-10. Largest source/native scaled final difference is 2.402e-8.
Seventy-five source runs stop at linesearch alpha zero above the requested
force tolerance, with largest source analytic position error 5.736e-8.
Their actual residual and a smallest-stiffness comparison bound remain in
each record. Native analytic/force requirements are unchanged. Nine fully
frozen initial cases have zero force and report a non-downhill source
search; 267 other source controls reach their force tolerance.

Thirty-six random 100-digit constrained quadratic checks, frozen-owner LJ
at distance 2^(1/6), nonzero frozen reaction energy, evaluation budgets and
State-metadata preservation are checked independently. A closed anisotropic
well U=(x^2+3*y^2)/2 starts at (1,1): the native backtracking sd steps are
(.75,.25) and (.375,-.125), with energies .375 and .09375. This checks fresh
downhill directions at successive steps.

The protocol checkpoint embeds a zero-step sd relaxation followed by NVE
and NVT stages. Its source JSON is deleted before execution; restoring the
saved trajectory reproduces remaining positions, velocities, forces and
pressure exactly. Unit tests also cover RATTLE dimer orientation, all
particle shapes, direct JSON/default-cg behavior, invalid methods and
unsupported nonconservative energy models. Static subspace coordinate
rounding uses the [reaction-aware method](../projected-minimization/README.md).
Accelerated variants, RESPA, box relaxation and damped minimizers were not
executed. Distinct source/native iteration paths are expected.
