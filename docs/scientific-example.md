# A sampled harmonic free-energy calculation

This example connects a physical simulation, cross-state energy evaluation,
TI, BAR and an uncertainty calculation. It uses two unit-mass particles
with a fixed center of mass and the potential `U = k |q|^2 / 2`, where `q`
is their relative position. The cell has open boundaries. The center-of-mass
factor cancels in the partition ratio, leaving three relative coordinates.
At temperature one with Boltzmann constant one, changing `k` from one to
four gives the analytic result `Delta F = (3/2) log(4) = 2.07944154168`.

Install the arrays extra, then run from the package root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.harmonic_free_energy --out /tmp/mw-harmonic
```

The command runs eight independent replicas at each of three timesteps
(`0.20`, `0.10`, `0.05`), with two endpoint windows per replica. Each trajectory
uses BAOAB with temperature one, damping time one and projected noise to
preserve zero center-of-mass momentum. Canonical relative positions and
velocities initialize each trajectory. After 20 time units of burn-in,
120 more time units are sampled once per time unit. The step count changes
with timestep, keeping the physical duration and sampling cadence fixed.
Seeds are declared by a fixed arithmetic rule; none were selected based on
the resulting estimates. All sampled cross-state energies are checked
against the harmonic law, and center-of-mass drift is bounded.

For TI, choose the path `k(lambda) = exp(lambda log(4))`. Its mean derivative
is constant analytically, so trapezoidal integration of the two endpoint
means has no quadrature bias in expectation. BAR uses `U1-U0` in window zero
and `U0-U1` in window one. A two-state MBAR calculation checks the first
replica at each timestep; BAR and two-state MBAR solve the same estimating
equation, so their agreement is an API control rather than independent
statistical evidence.

## Results and uncertainty

The [saved evidence](../benchmarks/results/harmonic-free-energy/results.json)
contains sampled energies, kinetic energies, relative distances, seeds,
hardware and runtime hashes. Values below use all 120 samples per window.
Intervals are approximate pointwise 95% Student intervals across the eight
replica estimates, with seven degrees of freedom. Correlated frames within
a trajectory are not treated as independent samples.

| Timestep | TI mean and half-width | BAR mean and half-width |
|---|---|---|
| 0.20 | 2.1313 +/- 0.0341 | 2.1679 +/- 0.0573 |
| 0.10 | 2.0754 +/- 0.0693 | 2.0882 +/- 0.0564 |
| 0.05 | 1.9849 +/- 0.1195 | 1.9812 +/- 0.1212 |

The generated paper table is authoritative for the displayed precision.
Both coarsest-step intervals exclude the analytic answer; the other four
full-sample intervals include it. This experiment does not establish
monotonic convergence or calibrated interval coverage. Prefix estimates
at 30, 60 and 120 samples show how the result changes with sampling, but
those nested estimates are correlated and are not independent tests.

Harmonic BAOAB configurational sampling has a special exact invariant
marginal in exact arithmetic, whereas its kinetic marginal has a timestep
bias. This makes the model useful for checking sampling and estimator wiring;
it does not establish timestep accuracy for anharmonic fluids. The report
includes relative-distance and kinetic-energy moments and the harmonic
kinetic prediction. See the original
[BAOAB analysis](https://arxiv.org/abs/1304.3269) for that distinction.

For a real material or molecular application, repeat the uncertainty analysis
with longer independent trajectories, check overlap and equilibration, and
test the relevant timestep and model parameters. Solver tolerances alone
do not measure statistical uncertainty.
