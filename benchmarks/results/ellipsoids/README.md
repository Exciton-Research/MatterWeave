# Ellipsoid and Gay-Berne validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.ellipsoids --lmp /path/to/lmp --out ellipsoid-results
python3 -m unittest tests.test_aspheres -v
```

Eight trajectories cover 458 frames of 27-particle systems with unequal
masses, random orientations/angular momenta and a tilted cell. Cases
include triaxial mixtures, ellipsoid/sphere mixtures, alternate mixing,
the LJ spherical limit, NVE, NVT with one or three thermostat variables,
thermostat substeps and a temperature ramp. All cases pass exact midpoint
restart for particle/orientation states, forces, torques, pressure and
thermostat state.

| Case | Frames | Largest quaternion difference | Largest position difference |
| --- | ---: | ---: | ---: |
| Triaxial ellipsoids, dt=0.002 | 51 | 2.98e-8 | 1.57e-13 |
| Triaxial ellipsoids, dt=0.001 | 101 | 7.44e-9 | 3.74e-14 |
| Mixed ellipsoid/sphere, mu=1 | 51 | 1.02e-7 | 1.49e-13 |
| Arithmetic mixing | 51 | 2.98e-8 | 1.57e-13 |
| LJ spherical limit | 51 | 1.12e-7 | 4.45e-15 |
| NVT, single thermostat | 51 | 3.22e-8 | 1.67e-13 |
| NVT, chain/substeps | 51 | 3.21e-8 | 1.72e-13 |
| NVT, temperature ramp | 51 | 3.18e-8 | 1.63e-13 |

Native principal-axis Hamiltonian splitting and reference Richardson
quaternion integration differ at finite timestep. The difference decreases
by about four when dt halves. Same-state forces agree within 3.13e-17,
torques within 9.11e-18 and potential energies within 2e-16.
Native NVE energy error per particle falls from 3.943e-11 to 9.857e-12
with timestep refinement. Independent unit tests verify second-order
NVT extended-energy convergence and time reversal.

Pressure comparisons use the center translational kinetic tensor and
pair virial. The reference pressure compute uses `temp`, not the
body-frame rotational tensor added by `temp/asphere`. NVT separately
uses `temp/asphere` with full 6*N temperature degrees of freedom.

## Reference mixed-shape torque discrepancy

The benchmark also checks one ellipsoid interacting with one LJ sphere
at mu=2. It numerically differentiates the reference's own energy with
respect to rotations. The native torque's largest error is 5.61e-13;
the reference torque differs by 4.234e-4. Its `gayberne_lj` helper omits
`mu*chi^((mu-1)/mu)` from the relative-well torque derivative. The
ellipsoid/ellipsoid helper includes this factor. The CPU OpenMP variant
calls the same pair helper.

This difference is preserved and reported. The benchmark does not tune
native torques to an inconsistent reference force. Controls use fully
anisotropic particles at mu=2 or mixed ellipsoid/sphere shapes at mu=1.
A regression test checks native mixed-shape energy derivatives at mu=2
and at noninteger exponents. A future reference fix is accepted and its
absence of a discrepancy is recorded.

## Independent analytic checks

Aligned uniaxial rods have eta=1.25, side chi=1 and end chi=0.2 for the
specified relative wells. Their side/end energies match the closed form
within 9e-19. A free principal-axis rotor matches the exact quaternion
within 9e-16 after 500 steps and retains its rotational energy exactly
in the measured run.

Tests additionally cover every Cartesian force and orientation torque
derivative, all six center virials, angular momentum balance, global
rotation covariance, fractional exclusions, body-axis inertia, six-degree
NVT thermostat acceleration, data/coefficient import, protocol changes,
CLI output, read-only snapshots and malformed checkpoint preservation.

[Equations, conventions, example and remaining scope](../../../docs/ellipsoids.md)
