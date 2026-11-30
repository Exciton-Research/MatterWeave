# Mixed funcfl alloy validation

Reproduce from MatterWeave with NumPy and a serial LAMMPS executable
containing MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/funcfl_alloy.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/funcfl-alloy
```

Reference: LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, unchanged source.
[results.json](results.json) records Python/NumPy versions, all controls,
analytic energies/forces/work, energy refinement, exact restarts and hashes
of the unchanged Cu/Ni/Ag potential files. Each source directory retains
its portable input, every funcfl file, physical data, dump, thermo values
and a checkpoint from the matched trajectory.

The 27 controls and 243 frames cover synthetic binary/ternary alloys with
different grids and signed charge profiles, published Cu-Ni/Cu-Ni-Ag/Ni-Ag
combinations, aliases, NULL overlaps, triclinic/slab/wire cells, NVE/NVT/NPT,
an analytic dimer and source clamping of a shorter input radial grid.
Explicit mass/temperature/pressure conversions match metal units, reference
masses are reset after pair_coeff, and controls use full 3N temperature and
MTK-off pressure at a fixed origin. Hybrid zero terms cover excluded pairs
only, preserving active EAM off-diagonal mixing.

| Quantity | Maximum absolute source difference |
| --- | ---: |
| Position | 2.23e-15 |
| Velocity | 3.47e-17 |
| Force | 8.00e-15 |
| Potential energy | 7.11e-15 |
| Pressure tensor | 1.82e-16 |

Four independent interior-grid dimer energy, force and cell-work checks
agree within `2.23e-15`. Energy drift refines by factors
`4.000003..4.000009`. All 27 source-control and 12 additional
point/sphere/body NVE/NVT/NPT/Langevin continuations are exact.

Common grid counts, four-point input resampling and signed cross tables
follow the pinned source. Runtime native Hermite endpoint/extrapolation
conventions remain unchanged; these trajectory comparisons stay within
their common interpolation range. The shorter input grid's resampling
clamp is tested separately. Numerical agreement does not establish
predictive accuracy of an alloy assembled from elemental models.
See [mixing, grid and unit conventions](../../../docs/funcfl-alloy.md).
