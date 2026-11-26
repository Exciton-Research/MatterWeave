# Ellipsoid constant-pressure validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.ellipsoid_pressure --lmp /path/to/lmp --out pressure-results
python3 -m unittest tests.test_asphere_npt -v
```

Nine reference trajectories cover 659 completed snapshots of 27-particle
systems. Spinning triaxial mixtures exercise isotropic and independent-axis
pressure control, three-link thermostats, substeps and target ramps.
Central-force spherical ellipsoids with zero spin exercise all six cell
components and applied deviatoric stress, retaining six thermostat degrees
of freedom per particle. Every trajectory passes exact midpoint restart
for positions, velocities, quaternions, angular momentum, forces, torques,
the current cell, pressure rates and thermostat/reference state.

| Control | dt | Largest position difference | Largest cell-component difference |
| --- | ---: | ---: | ---: |
| Isotropic, spinning | 0.002 | 2.20e-7 | 3.76e-7 |
| Isotropic, spinning | 0.001 | 1.12e-7 | 1.91e-7 |
| Independent axes, spinning | 0.002 | 2.51e-7 | 4.28e-7 |
| Independent axes, spinning | 0.001 | 1.27e-7 | 2.18e-7 |
| Isotropic, target ramps | 0.002 | 4.70e-7 | 8.02e-7 |
| Triclinic, central | 0.002 | 2.90e-7 | 4.62e-7 |
| Triclinic, central | 0.001 | 1.48e-7 | 2.35e-7 |
| Applied stress, central | 0.002 | 3.76e-7 | 5.16e-7 |
| Applied stress, central | 0.001 | 1.91e-7 | 2.62e-7 |

Same-state force, torque and energy differences are below 2.5e-17,
8.6e-18 and 8.4e-17, respectively. Native symmetric rotor integration and
shear splitting differ from reference Richardson rotation and pressure
integration. Trajectory differences decrease on timestep refinement;
quaternion errors for spinning controls decrease by four.

## Independent mechanical checks and comparison conventions

Eight additional native runs exercise genuinely anisotropic spinning
particles with the default MTK correction in all four pressure modes,
with single and three-link thermostats. At fixed duration, halving dt
from 0.004 to 0.002 reduces the largest extended-energy error by ratios
0.2499996 to 0.250553. Errors per particle at the refined timestep range
from 3.78e-7 to 1.02e-6. Every case also passes exact restart. An ideal
spinning gas's piston acceleration agrees with the closed form exactly
in the measured calculation.

Unit tests independently differentiate cell shear energy with fixed
orientations, check all four pressure modes for time reversal to rounding
precision, check full-body thermostat acceleration and verify that spin
does not enter the center pressure drive. They also cover ramps, reference
resets, CLI dumps/thermodynamics, protocol transitions, old version 21
archives and malformed version 22 checkpoint rejection.

The full source suite passes 284 tests; the standard-library-only run
passes with 135 optional-dependency skips. Eight point-particle pressure
trajectories (four modes, one/three-link baths, 208 snapshots) are bitwise
identical to the preceding installed milestone, including extended energy
and thermostat/reference state. Eleven older checkpoint compatibility
fixtures also retain exact continuation.

All reference controls use translational center pressure. The reference's
default asphere pressure includes spin, and its MTK kinetic correction
also includes spin even with an explicit translational pressure compute.
Spinning controls therefore explicitly disable MTK in both engines.
The central zero-spin controls retain MTK. For noncentral forces the
native upper-triangular cell dynamics additionally use the lower virial
components required by coordinate work; reference comparisons of shear
are restricted to central-force controls, while native noncentral shear
is tested independently by energy derivatives and conservation. These
conventions are exposed rather than adjusting native forces to fit a
different pressure definition.

[Equations, examples, references and remaining scope](../../../docs/ellipsoids.md)
