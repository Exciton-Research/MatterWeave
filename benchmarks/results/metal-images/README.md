# Primitive EAM and ADP image validation

Reproduce from the MatterWeave repository with NumPy and a serial LAMMPS
executable containing MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/metal_images.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/metal-images
```

Reference: LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Python/NumPy versions and
SHA256 hashes of all five unchanged published coefficient files appear in
[results.json](results.json). Each source directory retains its portable
`in.run`, `system.data`, `params`, dump and extracted thermo values. It also
contains a checkpoint made midway through the matched trajectory.

The 24 controls provide 216 matched frames: emitter-density EAM,
receiver-dependent Finnis-Sinclair EAM and ADP in triclinic, slab and wire
cells; independent one-particle EAM and anisotropic-quadrupole ADP in
NVE/NVT/NPT; unchanged Cu funcfl, Cu-Ni alloy, Fe-P FS, Ni ADP and Al-Cu ADP
tables, including aliased elements and explicit NULL mappings with overlaps.
The source uses metal units, with explicit native mass/temperature/pressure
conversion, full 3N temperature and selected-axis MTK-off pressure. Tabulated
masses imported by pair_coeff are reset to the supplied physical masses.

Maximum source differences:

| Quantity | Maximum absolute difference |
| --- | ---: |
| Position | 6.67e-16 |
| Velocity | 2.78e-17 |
| Force | 3.90e-14 |
| Potential energy | 2.85e-14 |
| Pressure tensor | 1.43e-14 |

Independent analytic density and anisotropic-quadrupole checks agree within
`3.91e-14` and `5.56e-17`, respectively, with exactly zero self-image force.
Three 54-particle replicated-cell controls agree within `9.44e-16`.
Three timestep refinements reduce energy drift by factors
`3.999994..4.000006`. All 24 source-control and 36 additional point/sphere/body
NVE/NVT/NPT/Langevin checkpoint continuations are exact. Four captured
pre-change nearest-image controls retain identical energies, forces and
cell work; their complete specifications and results are in
[legacy-baseline.json](legacy-baseline.json).

These are matched numerical controls and analytic checks, not an assessment
of the predictive accuracy of a fitted material model. See the
[counting and derivative conventions](../../../docs/metal-images.md).
