# Free-energy paths, Bennett estimation and thermodynamic integration

These standard-library helpers complete the analysis of
[energy perturbations](free-energy.md). They consume explicit sampled work
or derivatives, return a free-energy difference in the input energy units,
and do not change a physical state or checkpoint.

```python
from matterweave import (bennett_free_energy, free_energy_path,
                        thermodynamic_integration,
                        finite_difference_integration)

change = bennett_free_energy(forward_work, reverse_work, temperature=.7)
path_change = free_energy_path(stage_work_samples, temperature=.7)
change_from_derivatives = thermodynamic_integration(parameters, derivatives)
change_from_small_work = finite_difference_integration(
    parameters, small_work_samples, temperature=.7, perturbation=.001)
```

Temperature and `boltzmann` must be positive, with `boltzmann=1` by default
in consistent reduced units. Energies must be finite. None of these
estimators supplies an uncertainty estimate, diagnoses ensemble overlap,
or establishes that sampling has equilibrated.

## Bennett acceptance ratio

`bennett_free_energy` expects nonempty forward work `U1-U0` sampled in
ensemble zero, and reverse work `U0-U1` sampled in ensemble one. It solves

```text
sum_i 1/(1 + (N0/N1)*exp((forward_i-DeltaF)/kT))
  = sum_j 1/(1 + (N1/N0)*exp((reverse_j+DeltaF)/kT))
```

The count correction includes unequal forward/reverse sample counts. For
equal counts this reduces to the source manual's acceptance-ratio equation.
The function evaluates logarithmic acceptance sums, so extreme energies
do not overflow or turn both sides into an underflowed zero. Precision
increases for energy/temperature ratios beyond the normal float range.

The initial interval is the minimum and maximum of all forward work and
negated reverse work. Constant work returns that work directly. Bisection
stops when the equation is satisfied or interval width is at most
`tolerance*max(kT, abs(DeltaF))`. Defaults are `tolerance=1e-12` and
`max_iterations=2048`; insufficient iteration budget reports an error.
Exchanging forward and reverse ensembles reverses the result's sign.

## Paths and integration

`free_energy_path` accepts a sequence of nonempty sample sequences, one
per alchemical stage. It sums each stage's normalized exponential average.
Optional `weights` supplies one weight sequence per stage, with the same
nonnegative-weight rules as `free_energy_difference`. Volume samples can
serve as these weights. Stage order is explicit; parameters and missing
stages are not inferred. Rational accumulation retains a small residual
when large positive and negative stage free energies cancel.

`thermodynamic_integration` accepts matching parameter and derivative
sequences with at least two points. Parameters must strictly increase;
the grid may be irregular and need not span zero to one. It returns

```text
sum_i (lambda_(i+1)-lambda_i)*(derivative_i+derivative_(i+1))/2
```

Signed derivatives are allowed. Products and sums use exact rational
contractions before final float conversion, preserving finite integrals
when an intermediate derivative sum would overflow.

`finite_difference_integration` accepts one sample sequence at each grid
point. Each contains `U(lambda+h)-U(lambda)` sampled at that point, with
a common nonzero signed `perturbation=h`. It divides each point's
exponential-average free-energy change by `h`, then integrates those
forward finite differences on the supplied grid. Optional nested `weights`
work as for paths. The contraction retains finite integrals even when the
individual numerical derivative would exceed float range. Choosing smaller
`h` controls the forward-difference bias; the function does not choose it.

## Source references and validation

References use revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [compute fep manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_fep.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/compute_fep.cpp), plus source
[BAR](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/bar.py),
[FEP](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/fep.py),
[NTI](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/nti.py), and
[FDTI](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/fdti.py) analysis tools.

Source BAR averages the two acceptance terms without the finite count
correction; matched comparisons use equal counts. Its bisection does not
return an exactly zero midpoint residual and can move away from an exact
root. An actual source audit retains the zero-work case. Native handles
that limit and logarithmic tails directly. Source BAR has a looser
`1e-4` interval target and twenty iterations. Native's interval and budget
are explicit and convergence failure is reported.

Source NTI/FDTI assume an equally spaced zero-to-one grid. Native also
accepts explicit irregular grids. Source FEP sums logarithms of already
averaged input factors; native accepts the original stage work samples
and averages them stably. Each source tool's own unit constant is matched
in comparisons. No source tool or physical simulation file is changed.

```sh
PYTHONPATH=. python3 -m benchmarks.free_energy_estimators \
  --lammps-root .. --out /tmp/free-energy-estimator-results
```

The [saved benchmark](../benchmarks/results/free-energy-estimators/README.md)
executes all four original source tools, retains their inputs and outputs,
and checks exact finite-state partition functions independently. Unit tests
cover unequal ensemble counts, sign reversal, extreme temperatures,
constant work, irregular grids, both perturbation directions, volume
weights, cancellation and convergence budgets.
