# Molecular exclusions with complete periodic images

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.image_exclusions \
  --lmp /path/to/lmp --out /tmp/image-exclusions
python3 -m unittest tests.test_image_exclusions -v
```

The unmodified serial reference is LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE/DIPOLE/MOLECULE.
[results.json](results.json) records 60 cases, 420 snapshots, 60 exact
native restarts and two additional fresh-process continuation checks.
Four-site compact chains use zero/fractional/full graph weights in
orthogonal and tilted primitive cells, with NVE/NVT and selected NPT.
Zero-stiffness source harmonic bonds define only the molecular topology.

| Model | Energy | Force | Torque | Pressure |
| --- | ---: | ---: | ---: | ---: |
| Direct charge Ewald | 1.49e-15 | 1.14e-14 | n/a | 1.29e-15 |
| Mesh versus source direct Ewald | 2.09e-12 | 5.80e-11 | n/a | 5.78e-12 |
| Dipole Ewald | 1.02e-15 | 4.53e-14 | 4.62e-15 | 4.56e-15 |

Entries are maximum absolute same-source-state differences after applying
the source conventions described below. The mesh controls use analytic
16^3 and ik 32^3 grids at assignment order eight, and retain their finite
grid error. MTK is disabled in pressure comparisons; pressure uses the
translational kinetic tensor.

## Source differences remain visible

Raw trajectory fields retain the source's interior erfc approximation and
rounded coul/long Gaussian coefficient. Raw charge force differences reach
5.84e-7; raw dipole force differences reach 2.39e-6 and torque 1.96e-7.
The [existing kernel corrections](../longrange-images/README.md) account
for these at the same source positions and orientations.

For a zero-weight special pair, source `pair_lj_cut_dipole_long.cpp`
retains a screened-minus-bare force/torque, but its energy branch requires
`factor_coul > 0` and omits the corresponding energy. The raw dipolar
energy discrepancy reaches 0.24551822. The separate same-state check adds
that omitted energy and the erfc correction to source output; it does not
change the source binary or apply an extra force correction. Fractional
and full-weight controls do not need the omitted-energy correction.
Native energy derivatives independently verify its conservative result.

The compact comparison chains have unique nearest excluded pairs inside
the real cutoff and source Cartesian half-box tests. Native uses the exact
nearest lattice displacement and applies the bare correction even outside
the real cutoff. These conventions can differ from source for extended,
ambiguous or strongly tilted molecules. Winding/image-resolved topology
remains outside the supported scope.

## Independent checks and regressions

Twelve dimer controls vary weight, real cutoff and charge/dipolar solver.
The excluded-minus-full periodic sum equals exactly one weighted bare pair
for energy, force, torque and full cell work, including a bare correction
outside the real cutoff. Independent lattice translations preserve these
results; the maximum identity/translation error is 1.71e-14.

Focused tests additionally check Cartesian energy gradients, all three
dipole orientation gradients, all allowed affine cell-work derivatives,
separate charge/polar composition, global/per-model input selection and
protocol continuation after deleting the original input. Mesh exclusion
cancels identically with its full periodic distribution and supports exact
NVE/NVT/xy-NPT restarts.

All 518 source and installed-wheel tests pass. The standard-library suite
passes with 225 array-dependent skips. The prior 56-case long-range image
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking requires Doxygen, which is absent.
[Equations and scope](../../../docs/image-exclusions.md).
