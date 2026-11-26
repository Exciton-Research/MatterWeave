# Rotational Langevin validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.asphere_langevin --lmp /path/to/lmp --out bath-results
python3 -m unittest tests.test_asphere_langevin -v
matterweave --input examples/ellipsoid-langevin.json --backend numpy \
  --body-temperature --pressure --checkpoint bath.npz > bath.csv
```

Four zero-temperature reference trajectories cover 304 frames of
27-particle systems with unequal masses. The spherical-shape controls
use rotational factor 10/3; the principal-axis triaxial controls use 1.
Position differences are below 4.5e-15, angular-momentum differences below
1.2e-16 and torque differences below 3.6e-15. Native symmetric rotor
splitting differs from reference Richardson orientation integration;
its quaternion difference falls from 2.16e-8 to 5.44e-9 for the spherical
control and from 5.44e-9 to 1.37e-9 for the principal-axis control when
dt halves. Every reference control passes exact midpoint continuation.

Three interacting triaxial-mixture runs with positive temperature also
pass exact restart for all particle/orientation states, actual integration
forces/torques and pressure. Cases include translation-only control,
rotational factors 1 and 10/3, particle selection, zero mean translational
noise and a temperature ramp. Stochastic reference trajectories do not
share the native random stream and are not compared point by point.

## Equilibrium and analytic checks

A separate 64-rotor free-body simulation runs 6000 steps at dt=0.001,
with temperature 0.5, translational damp=0.1 and rotational factor 1.5.
After 1000 equilibration steps, 201 snapshots provide 12864 individual
particle samples per energy. Samples are correlated; the acceptance
gates allow 6% error in temperatures/means and 15% in energy variance.

| Quantity | Measured | Expected |
| --- | ---: | ---: |
| Body x temperature | 0.50859 | 0.5 |
| Body y temperature | 0.49168 | 0.5 |
| Body z temperature | 0.49126 | 0.5 |
| Mean translational energy | 0.74551 | 0.75 |
| Mean rotational energy | 0.74576 | 0.75 |
| Translational energy variance | 0.36338 | 0.375 |
| Rotational energy variance | 0.36550 | 0.375 |

Unit tests independently check the exact discrete cold-drag recurrence,
convergence to exponential damping, particle-ID selection, covariance of
the bath under a global rotation and independence of translational and
rotational streams. A 30000-rotor single-evaluation test measures all
diagonal and off-diagonal noise covariances in body coordinates against
`2*T*gamma*I/dt`, allowing 1.5% sampling error. Analytic dissipated power
at equipartition matches `-3*gamma*T` within 2e-14. Further checks cover
identical scalar/NumPy trajectories, protocol boundaries, CLI/restart,
malformed archives, invalid factors and exclusive thermostat selection.

The full source and installed-wheel suites pass all 290 tests. The minimal
standard-library run passes with 138 optional-dependency skips. Four
point-particle Langevin cases, covering ramps, particle selection and zero
mean noise, retain bitwise identical scalar and NumPy trajectories across
208 snapshots. Thirty-eight existing sphere, triclinic/stress and ellipsoid
checkpoints retain bitwise identical continuation across 152 snapshots;
eleven older version 1-11 fixtures also pass exact continuation checks.

## Reference frame convention

For a generally oriented triaxial particle, native drag is
`-angmom*L/damp`, and body noise is rotated into space. In the reference,
`mq_to_omega` produces space angular velocity, but `angmom_thermostat`
multiplies it directly by unrotated principal moments and adds noise with
those moments directly to space torque components. The KOKKOS suffix
has the same expression. A zero-temperature initial-state probe gives
a largest native/reference torque difference of 0.49284. The reference
matches its laboratory-diagonal expression within 1.4e-15; native drag
matches its own covariant analytic expression within 1.2e-16. This frame
convention difference is explicit. Neither cold controls nor native
equilibrium checks hide it by fitting the native bath to the reference.

[Parameters, equations and scope](../../../docs/ellipsoids.md)
