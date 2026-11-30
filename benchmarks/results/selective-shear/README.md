# Selected shear pressure validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.selective_shear --lmp /path/to/lmp --out /tmp/selective-shear
python3 -m unittest tests.test_selective_shear -v
```

[results.json](results.json) records every subset of xy/xz/yz under both
hydrostatic and reference-cell stress loading, at dt .001 and .0005.
The 32 comparisons use three-element thermostat chains and serial LAMMPS
revision `06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
All checkpoint continuations are exact. Raw trajectory differences and
same-state force, energy and pressure differences are recorded separately.

The native integrator preserves full affine motion even for omitted shear
generators, while source skips inactive tilt updates. Runs start with
zero tilts; halving the timestep reduces the measured tilt differences.
Eight independent ideal-gas calculations check initial shear acceleration.
Tests also cover normal advection of inactive tilts, thermostat degrees of
freedom, extended-energy convergence and point/sphere/ellipsoid restarts.
[Equations and intentional differences](../../../docs/selective-shear.md).
