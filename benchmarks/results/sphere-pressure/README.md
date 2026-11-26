# Sphere constant-pressure validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.sphere_pressure --lmp /path/to/lmp --out pressure-results
python3 -m unittest tests.test_sphere_npt -v
```

Eighteen reference trajectories cover 3598 snapshots. Unequal-mass,
polydisperse 27-sphere LJ fluids exercise isotropic, independent-axis,
triclinic and applied-stress modes, thermostat chains, substeps and target
ramps. Oblique Hooke/history and Hertz/history contacts additionally
exercise isotropic and independent-axis pressure control with friction
and damping. Every trajectory passes exact midpoint continuation of
positions, velocities, spin, actual forces/torques, complete cell,
pressure rates, thermostat/reference state, lower shear virial and history.

| Spinning fluid | dt | Largest position difference | Largest cell-component difference |
| --- | ---: | ---: | ---: |
| Isotropic | 0.002 | 4.38e-7 | 7.49e-7 |
| Isotropic | 0.001 | 2.23e-7 | 3.81e-7 |
| Independent axes | 0.002 | 1.41e-6 | 2.41e-6 |
| Independent axes | 0.001 | 7.15e-7 | 1.23e-6 |
| Triclinic | 0.002 | 1.46e-6 | 2.44e-6 |
| Triclinic | 0.001 | 7.40e-7 | 1.24e-6 |
| Applied stress | 0.002 | 1.70e-6 | 2.92e-6 |
| Applied stress | 0.001 | 8.63e-7 | 1.49e-6 |

The fluid/reference pressure splitting differs at finite timestep; cell
errors decrease by about two when dt halves. Each case uses an absolute
error gate of 2e-5 across its recorded quantities. A ramp case and a
zero-spin MTK-enabled control pass the same gate.

Stiff contacts amplify the coordinate differences into force differences.
Those cases compare dt=0.0005 with 0.0000625 at fixed duration 0.04.
The largest Hooke force difference falls from 1.13911e-4 to 1.42379e-5;
the largest Hertz force difference falls from 1.30393e-5 to 1.64683e-6.
Coarse cases have an explicit absolute gate of 2e-4, refined cases 2e-5.
Both force and cell errors must additionally fall below 0.15 of their
coarse values when the timestep decreases by eight. The measured force
ratios are about 0.125 to 0.127. These convergence checks expose the
finite-step difference rather than treating it as identical integration.

## Independent mechanics and numerical conventions

Eight native spinning-fluid controls use the default MTK correction in all
four modes, with one/three-link chains. Halving dt from 0.004 to 0.002
reduces extended-energy errors by ratios 0.2499988 to 0.250604. Refined
errors range from 2.31e-7 to 3.82e-7 per particle. All eight also pass exact
restart. An ideal spinning gas's translational piston acceleration agrees
with its closed form exactly in the measured calculation.

Unit tests independently check all lower contact-virial components,
including their nonsymmetry, against direct force moments, and verify the
shear piston response. They also check fixed radii, full `6*N` thermostat
masses, exclusion of spin from center pressure, time reversal for every
mode, ramps/reference resets, all-mode Hooke/Hertz history restart, CLI
and protocol continuation, and malformed version 25 archive rejection.
Friction/history dynamics have stored elastic energy, without a conserved
extended-energy claim.

Reference spinning controls explicitly select translational pressure and
disable MTK, because LAMMPS's sphere temperature/MTK conventions include
spin. The native default retains MTK with translational kinetic correction.
Noncentral shear uses the lower contact virial required by coordinate
work; reference contact comparisons use modes without independent shear
control, while native noncentral shear is independently tested. The
default MTK energy checks use genuine spinning states in all four modes.

The shared thermostat energy diagnostic now explicitly sums ordinary
floats. Python 3.12+ compensates native-float sums, while NumPy scalar sums
otherwise take a different rounding path after JSON restores a chain.
The correction affects diagnostic rounding only; particle equations and
thermostat state evolution are unchanged.

The source and installed-wheel suites pass 305 tests; the minimal
standard-library suite passes with 151 optional-dependency skips. Sixty-three
existing version 17-24 archives retain identical particle trajectories and
ensemble state across 252 continuation snapshots. The largest change in
an older extended-energy diagnostic is 2.22e-16. Eleven version 1-11
fixtures also retain exact continuation. The documented pressure example
runs 201 frames with evolving volume and finite extended energy.

[Equations, example and source references](../../../docs/sphere-contacts.md)
