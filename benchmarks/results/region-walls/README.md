# Fixed region confinement validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.region_walls \
  --lmp /path/to/lmp --out /tmp/region-walls
python3 -m unittest tests.test_region_walls -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with COLLOID enabled.
[results.json](results.json) records 158 cases, 530 snapshots and 62
exact checkpoint continuations. Four primitive families cover both sides,
all cylinder axes, finite/infinite cylinders, interior multiface contacts,
exterior edges/corners, arbitrary planes, selected IDs and translated
periodic images. Six analytic wall laws are exercised. Noncolloid
trajectories include NVE/NVT/coupled xy NPT for each primitive family.
Two additional 343-particle LJ fluids run inside a spherical cavity with
NVE or coupled xy pressure control.

| Observable | Maximum absolute difference after stated corrections |
| --- | ---: |
| Positions | 1.78e-14 |
| Velocities | 5.43e-13 |
| Forces | 2.15e-13 |
| Potential energy | 2.36e-11 |
| Kinetic energy | 2.32e-13 |
| Pressure tensor | 6.00e-15 |
| Box lengths | 0 (identical) |

Units are reduced. No correction is applied to the five noncolloid
laws or fluid trajectories. Completed-velocity thermo uses independent
computes; partial-axis MTK is off to match the source equations.

Source region/colloid is compared at identical coordinates only. It applies
the opposite force, uses a positive attractive energy term and subtracts
a radius-independent cutoff offset. Raw discrepancies are retained,
reaching .09403 in energy, .003317 in force and 2.7153e-6 in pressure.
The corrected static comparison flips source force/traction and adds
the closed-form energy correction per contact:

```text
offset_source - U_native_bare(rc, radius) - 2*attraction_positive(r, radius)
offset_source = epsilon*sigma^6/(7560*rc^9) - epsilon/(6*rc^3)
```

Native colloid retains the conservative analytic planar law at surface
distance, with per-radius shifts. It is not tuned to these source errors.
Its NVE energy errors at timesteps .01, .005, .0025 are 1.40933e-7,
3.52295e-8, 8.80713e-9, with refinement factors 4.00043 and 4.00011.
No source colloid trajectory agreement is claimed.

Independent tests cover all six analytic laws plus user tables/formulas,
Cartesian energy gradients, all nine fixed-region cell-work derivatives,
closest points, geometry/domain validation, nonunique normals, reactions,
selection and periodic-image invariance. Point/sphere/ellipsoid NVE/NVT/
triclinic NPT restart exactly. A protocol continues after its run and
nested table files are deleted. Source-path protection includes nested
tables and Gaussian charge exponent files.

All 452 source and installed-wheel tests pass. The standard-library run
passes with 203 NumPy-dependent skips. Eleven historical checkpoint
formats continue exactly; 63 archived pressure continuations preserve
their prior digest. Parent source style checks pass; full documentation
checking remains blocked by missing Doxygen.
