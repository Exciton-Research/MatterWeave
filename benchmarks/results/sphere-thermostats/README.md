# Sphere thermostat validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.sphere_thermostats --lmp /path/to/lmp --out bath-results
python3 -m unittest tests.test_sphere_thermostats -v
```

Ten matched trajectories cover 890 snapshots. Four polydisperse,
unequal-mass 27-sphere LJ fluids exercise NVT with one/three-link chains,
substeps, target ramps and zero-temperature Langevin `omega` damping.
Six oblique two-sphere contact cases exercise NVT and Langevin for Hooke,
Hooke/history and Hertz/history forces, with friction and damping.
Every case passes exact midpoint continuation of positions, velocities,
spin, actual forces/torques, pressure and thermostat/contact state.

| Case family | Largest position difference | Largest angular-velocity difference | Largest force difference |
| --- | ---: | ---: | ---: |
| Sphere-fluid NVT | 8.89e-16 | 3.00e-15 | 1.01e-17 |
| Sphere-fluid cold Langevin | 0 | 2.23e-16 | 2.23e-16 |
| Contact NVT | 0 | 7.78e-16 | 3.56e-15 |
| Contact cold Langevin | 0 | 1.12e-16 | 5.33e-15 |

Six further native contact runs pass exact continuation during NVT ramps
and finite-temperature selected-particle Langevin ramps with zero mean
translational noise. Reference stochastic trajectories do not share the
native random stream and are not compared point by point. Mechanical
pressure uses center translation and contact virial, excluding spin and
the bath contribution. Reference temperature computes retain all `6*N`
thermostat degrees of freedom.

## Analytic and equilibrium checks

The exact discrete cold-drag recurrence agrees within 3.34e-16. Independent
unit checks measure the initial NVT acceleration against a full `6*N`
thermostat mass, including spin; verify the spherical `10/3` friction
factor; test all diagonal/off-diagonal noise covariances over 30000
particles against `2*(10/3)*I*T/(damp*dt)`; and verify particle selection,
stream independence and the translational-only default.

For the conservative LJ fluid, halving dt from 0.004 to 0.002 reduces
extended-energy errors per particle from 7.16064e-7 to 1.79016e-7 with
one chain variable, and from 2.26361e-6 to 5.67399e-7 with three. Ratios
are 0.250000 and 0.250661. Conservative NVT also reverses to roundoff in
unit tests. Dissipative/history contacts deliberately report no conserved
extended-energy diagnostic.

A separate free-sphere Langevin simulation uses 64 unequal-mass,
unequal-radius particles at temperature 0.5, damp=0.2 and dt=0.001.
After 1000 equilibration steps of 6000, 201 snapshots give 12864 individual
particle samples per energy. Samples are correlated; validation permits
6% error in means and 15% in variances.

| Quantity | Measured | Expected |
| --- | ---: | ---: |
| Mean translational energy | 0.73530 | 0.75 |
| Mean rotational energy | 0.75466 | 0.75 |
| Translational energy variance | 0.34073 | 0.375 |
| Rotational energy variance | 0.37171 | 0.375 |

Execution tests additionally cover CLI body temperatures and dumps,
NVT/Langevin/NVE protocol transitions, exact history restart and malformed
version 24 checkpoint rejection. Versions 17/18 remain readable.
The full source and installed-wheel suites pass 298 tests; the minimal
standard-library run passes with 144 optional-dependency skips. Thirty-eight
existing version 17-22 archives retain bitwise identical continuation over
152 snapshots, and eleven older version 1-11 fixtures also retain exact
continuation. The documented staged example matches uninterrupted CLI
output exactly across its checkpoint boundary.

[Equations, example, reference sources and remaining scope](../../../docs/sphere-contacts.md)
