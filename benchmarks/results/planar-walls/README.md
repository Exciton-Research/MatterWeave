# Planar confinement and noncentral cell work

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.planar_walls \
  --lmp /path/to/lmp --out /tmp/planar-walls
python3 -m unittest tests.test_planar_walls tests.test_point_cell_work -v
```

The unmodified serial reference is LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with COLLOID enabled.
[results.json](results.json) records 72 comparisons, 180 snapshots and
18 exact checkpoint continuations. Cases cover six wall laws, six faces,
selected IDs, periodic-normal override and translated periodic images,
NVE/NVT/selected-axis NPT, spherical colloids and two 256-particle LJ
fluid channels with a nonperiodic wall normal.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Position | 7.11e-15 |
| Velocity | 1.05e-12 |
| Force | 1.23e-13 |
| Potential energy | 6.26e-12 |
| Kinetic energy | 8.92e-13 |
| Pressure tensor | 4.53e-14 |
| Box lengths | 0 (identical) |

Comparisons use the reference's energy shift and wall-distance traction
virial. Independent thermo computes measure completed velocities. MTK
is disabled in partial-axis comparisons to match reference equations.
Native force shifts and all nine position-work components are checked
independently. A 100-digit energy oracle and five-point derivatives cover
all six laws, three cutoff modes, distances within 1e-15 of the cutoff
and colloid radii down to 1e-15.

Point triclinic/stress integration now retains lower virial components
for noncentral coordinate work. A laboratory z force creates no artificial
xz/yz shear. Halving timesteps .004, .002, .001 reduces maximum extended
energy error from 8.61e-7 to 2.15e-7 to 5.38e-8 for a uniform field, and
1.80e-6 to 4.51e-7 to 1.13e-7 for a held wall: factors approximately four.
Tests also cover QTPIE, relative QEq, ReaxFF field response and custom
nine-component callbacks through triclinic/stress checkpoint continuation.
Older trajectories affected by the previous work error follow the corrected
law on continuation; 63 archived symmetric-force pressure continuations
remain unchanged.

Validation: 433 source and installed-wheel tests pass; the standard-library
run passes with 197 NumPy-dependent skips. Eleven historical checkpoint
formats continue exactly. Parent source style checks pass; its full
documentation check remains unavailable because Doxygen is absent.
