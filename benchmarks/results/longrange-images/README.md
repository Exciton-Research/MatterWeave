# Native charge and dipole image validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.longrange_images \
  --lmp /path/to/lmp --out /tmp/longrange-images
python3 -m unittest tests.test_longrange_images -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE/DIPOLE enabled.
[results.json](results.json) records 56 cases, 368 snapshots and 56 exact
native continuations. Fifteen direct-charge cases cover three splitting
parameters, tilted/orthogonal cells, NVE/NVT, selected xy NPT and static
backgrounds. Nineteen mesh cases cover analytic/ik differentiation,
16/32 grids, both geometries and the same ensemble/background controls.
Twenty-two polar cases cover finite cut/shifted/Ewald dipoles, single-site
anisotropic lattices, finite dipolar wires and spherical-body ensembles.

All raw source trajectory differences are retained. Separate same-source-
state checks account for known source numerical/virial conventions, rather
than changing the reference binary or discarding the raw result.

| Model | Energy | Force | Torque | Pressure |
| --- | ---: | ---: | ---: | ---: |
| Direct charge Ewald | 4.86e-17 | 5.13e-17 | n/a | 2.70e-17 |
| Mesh versus source direct Ewald | 4.59e-12 | 2.06e-10 | n/a | 5.91e-12 |
| Dipole cut, no correction | 4.06e-16 | 1.21e-16 | 5.12e-17 | 6.42e-17 |
| Dipole shifted force, no correction | 6.94e-17 | 9.72e-17 | 1.74e-17 | 5.21e-17 |
| Dipole Ewald | 4.16e-17 | 6.72e-17 | 1.14e-17 | 3.43e-17 |

Entries are maximum absolute matched-state differences in reduced units.
The mesh entries include its remaining reciprocal-grid approximation.
Finite dipole controls use their source pair styles without correction.
Source dipole DLM and native rigid-rotor splitting may have small trajectory
differences; those are preserved in the raw fields.

## Source conventions

Source coul/long uses an interior erfc polynomial and a rounded Gaussian
prefactor from `src/ewald_const.h`. Native uses exact functions. The
correction sums their analytic difference over the same image pairs,
including the self half lattice. Dipole/long uses exact Gaussian
prefactors, so only its erfc-kernel difference is corrected. The source
charge real-space lookup table is disabled to isolate these formulas.

Source standard Ewald includes background energy but omits its diagonal
virial. Static background checks add its volume derivative to source
pressure for the matched-state comparison. Raw pressure discrepancies up
to 1.14e-3 are retained. Source background pressure is not used to drive
a supposedly matched background NPT trajectory.

Raw direct charge force differences reach 1.32e-8 and energy differences
2.53e-8. Raw dipolar Ewald differences reach 1.02e-8 in force, 2.37e-9 in
torque and 2.39e-8 in energy. The corrected table above isolates these
known source conventions and the mesh approximation from image counting.

## Independent analytic and restart checks

CsCl's Madelung energy is checked with three splitting parameters and
complete real-image sums: maximum energy error 3.34e-15, with the expected
virial trace. Shifting the crystal off the mesh nodes gives these grid
convergence measurements at assignment order eight:

| Mesh | Energy error | Maximum force error |
| --- | ---: | ---: |
| 12^3 | 1.754e-8 | 3.011e-7 |
| 24^3 | 4.773e-11 | 1.387e-9 |
| 32^3 | 1.725e-12 | 1.698e-10 |
| 48^3 | 1.111e-13 | 7.135e-12 |

Three splitting parameters also reproduce cubic single-site dipole energy
`-2*pi*mu^2/(3*V)`, with energy error at most 1.12e-16, torque at most
1.35e-16, and virial trace three times the energy. Tests additionally
check nonzero anisotropic self torque against orientation derivatives,
all allowed affine work derivatives including lower shear components,
charge/dipole decomposition, background splitting invariance, mesh force
gradients, cache isolation and sixteen exact body/ensemble continuations.

Two benchmark continuations also run in fresh Python processes, checking
mesh and polar-body snapshots against the original trajectory's byte digest.
The shared zero-initial-spin regression independently reproduces the old
restart discrepancy and checks implicit/explicit zero initialization.
[Equations and scope](../../../docs/longrange-images.md) describe the
primary-cell correction terms and retained dipole torque.

All 511 source and installed-wheel tests pass; the standard-library run
passes with 223 NumPy-dependent skips. The prior 234-case central image
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
