# Native ACKS2 and reactive-water validation

Run from the MatterWeave repository with NumPy and two serial LAMMPS
executables built from revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.acks2_materials --lmp /path/to/unmodified/lmp \
  --matched-lmp /path/to/aligned/lmp --lammps /path/to/lammps \
  --out /tmp/acks2-materials
python3 -m unittest tests.test_acks2 -v
```

Build the second reference from an independent clone, applying only the
published [solver-constant patch](../../acks2_reference.patch):

```sh
git clone /path/to/lammps /tmp/lammps-acks2-reference
git -C /tmp/lammps-acks2-reference checkout 06428256f980b63d014d81b9ad973a6141976a1b
git -C /tmp/lammps-acks2-reference apply /path/to/matterweave/benchmarks/acks2_reference.patch
cmake -S /tmp/lammps-acks2-reference/cmake -B /tmp/lammps-acks2-build \
  -D BUILD_MPI=off -D BUILD_OMP=off -D PKG_REAXFF=on \
  -D PKG_MOLECULE=on -D DOWNLOAD_POTENTIALS=off
cmake --build /tmp/lammps-acks2-build
```

Build the unmodified reference with the same options and no patch.
MatterWeave requires neither executable at runtime.

[results.json](results.json) records twelve comparisons, input hashes,
raw errors, four exact checkpoint continuations and independent diagnostics.
Seven stretched-water geometries cover O-H distances from 0.96 to
5.5 Angstrom. Water-dimer trajectories use NVE, NVT and triclinic NPT.
Imported dynamics use exactly the first 32 complete water molecules
(96 atoms) in the supplied periodic cell. A separate static comparison
uses **all 1,000 molecules, 3,000 atoms** in `examples/reaxff/water/data.water`.
The subset trajectory is not presented as a dense-liquid benchmark.

| Observable across matched cases | Maximum absolute difference |
| --- | ---: |
| Cartesian force | 2.10e-10 kcal/mol/Angstrom |
| Equilibrium charge | 5.72e-14 elementary charge |
| Pressure tensor | 1.03e-14 kcal/mol/Angstrom^3 |
| Cell vectors | 1.10e-11 Angstrom |
| Force versus five-point energy derivative (small/96-atom cases) | 3.48e-8 kcal/mol/Angstrom |
| Energy, excluding full-system reduction discussed below | 2.10e-11 kcal/mol |

The full liquid's raw total-energy difference is `2.49e-7` kcal/mol at
an energy of about `-254898.392` kcal/mol (relative `9.76e-13`). Each
reference energy component agrees with its native counterpart within
`9.86e-9` kcal/mol, and their sums differ by `1.01e-8` kcal/mol. The
reference's own reported total differs from the sum of its components by
`2.46e-7` kcal/mol in a single force evaluation. The benchmark preserves
these measurements, checks each component within `5e-8` kcal/mol, and
uses a stated relative total-energy tolerance of `2e-12` for this large
case. Other cases retain the original absolute energy gate.
Full-system forces agree within `2.72e-12` kcal/mol/Angstrom and charges
within `2.48e-14`; pressure agrees within `2.26e-15` in native units.

The full static benchmark takes 53.63 s through the ordinary dynamics
entry point (including initialization and repeated evaluation). Peak
process memory is about 4.10 GiB on this Linux/Python 3.14.4 system.
A separate one-solve profile took 8.72 s for charge equilibration,
77 iterations, and 23.73 s for an equilibrated energy/force evaluation.
The five-frame 96-atom trajectory takes 0.282 s. These are single-process
Python reference-kernel measurements. Dense reactive derivative graphs
remain expensive; these runs do not establish chemical stability or
force-field accuracy for arbitrary materials.

## Reference conventions

The reactive energy uses Coulomb constant `332.06371` and self/auxiliary
conversion `23.02`, so native variational charges use their ratio.
Unmodified LAMMPS uses separately rounded `14.4` in its charge solver.
The benchmark checks its charges against independent native standalone
ACKS2 with that coupling, then evaluates the full reactive model at those
fixed charges. Both original-reference cases pass; maximum charge error
is `3.00e-15`, force error `1.16e-10`, and energy error `5.46e-12`.
Default variational versus source-convention charges differ by up to
`0.00250` elementary charge on these configurations. This intentional
numerical-convention difference is retained in the results.

Fully variational comparisons use the separately built reference with
only its solver constant changed to `332.06371/23.02`. Pair-energy and
force code and the force-field file are unchanged. No patched reference
is described as an unmodified LAMMPS comparison.

The reference BiCGStab early exit also compares a **squared absolute
residual directly to the requested tolerance**, while its outer loop
uses a relative residual norm. Matched comparisons request `1e-28` to
avoid an early exit around `1e-7` absolute residual. Additional results
retain nominal `1e-14` runs at four weak-bond geometries: charge errors
against an independent dense augmented solve reach `1.56e-8` in the
reference, versus at most `3.56e-15` natively. Raw reference force and
energy differences from those nominal-tolerance runs are published,
rather than folded into the matched-results table.

## Independent and integration checks

Analytic dimers check the minimum energy, force and vanishing charge at
kinetic separation. The trace includes a gap of `1e-6` Angstrom from
the kinetic cutoff, exact cutoff, and fully separated atoms. Unit tests
also check a dense four-site constrained solution, extremely weak links
below `1e-40`, a 66-site weak graph, all Cartesian and six strain
derivatives, fixed-charge auxiliary response, rejection of unstable
zero-residual stationary points, convergence failures, excluded types,
minimization, scalar/array agreement, embedded input files and protocols.
Standalone and reactive models continue exactly in NVE, NVT and all four
native pressure modes.

All 389 source and installed-wheel tests pass. The standard-library
suite passes with 173 NumPy-dependent skips. The fourteen archived QEq
ReaxFF checkpoints retain identical completed snapshots; older checkpoint
formats and the 63 pressure archives also retain their results.
Parent source checks pass; documentation checks cannot complete because
Doxygen is absent. [Equations, solver scope and references](../../../docs/acks2.md).
