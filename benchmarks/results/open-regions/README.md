# Open-container validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.open_regions \
  --lmp /path/to/lmp --out /tmp/open-regions
python3 -m unittest tests.test_open_regions -v
```

Unmodified serial LAMMPS 13 Nov 2026 is revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records 363 comparisons, 1893 snapshots and
255 exact restarts, plus an 11-frame face-passage comparison with exact
restart. Reference cases cover open blocks/prisms, all cylinder/cone axes,
inside/outside contacts, lateral surfaces/caps, all faces removed, six
analytic laws and NVE/NVT/coupled xy NPT.

| Observable | Maximum matched/corrected difference (reduced units) |
| --- | ---: |
| Positions | 8.89e-15 |
| Velocities | 5.43e-13 |
| Forces | 5.98e-13 |
| Potential energy | 5.25e-14 |
| Kinetic energy | 2.32e-13 |
| Pressure tensor | 2.14e-16 |
| Box lengths | 0 (identical) |

Colloid static cases retain the previously documented closed-form
corrections; all raw differences remain recorded. Cone caps are open in
all-axis cases, so the source y-cap direction defect is inactive.
Partial-axis MTK is off and independent thermo computes measure completed
velocities. The passage case crosses the open face with positions
identical to the reference and no artificial surface at the opening.

Reference mode reproduces the change from multiple interior contacts to
one exterior contact. An independent test measures an energy drop .049
at a top opening near two side walls. The native additive mode instead
sums bounded-face energy on both sides. Across that same opening its
energies agree within roundoff. Passage timesteps .01, .005, .0025 give
maximum energy errors 3.47414e-7, 8.68536e-8, 2.17134e-8: refinement
ratios 4.0000011 and 4.0000004. This mode is independently validated;
it is not claimed to reproduce reference contact-selection trajectories.

Tests cover Cartesian/nine-component work derivatives in both modes,
face labels, edge/rim projections, ignored side setting, empty surfaces,
closed-face errors, recursive safe specifications, pressure restart and
remaining protocol stages after deleting the original run file.

All 462 source and installed-wheel tests pass. Standard-library validation
passes with 205 NumPy-dependent skips. The previous 225-case primitive
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 pressure archives remain exact. Parent source checks pass;
full documentation checking remains blocked by missing Doxygen.
