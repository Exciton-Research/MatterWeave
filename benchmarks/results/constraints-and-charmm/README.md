# Molecular constraints and native CHARMM validation

These measurements use Python 3.14.4, NumPy 2.5.5, one CPU worker and one
FFT/BLAS thread. Raw trial times, code/input hashes and numerical errors are
saved alongside this file. External comparisons use LAMMPS 22 Jul 2025 Update 4.

## Water throughput and exact agreement

The same self-contained 4500-atom, 1500-molecule water input was run three
times per implementation. Every step computes pressure and continuous
constraint forces. Initial force/setup time is recorded separately.

| Implementation | Median time for 10 steps | Steps/s |
| --- | --- | --- |
| Unchanged installed baseline | 30.0758 s | 0.3325 |
| Batched constraints | 8.7155 s | 1.1474 |
| Final batches, inactive-LJ-site filtering and exact erfc argument batching | 6.3719 s | 1.5694 |
| Current engine with retained scalar constraint solver | 27.6220 s | 0.3620 |

The final implementation is 4.72 times faster than the installed baseline.
The scalar-mode comparison is reproducible entirely with the current source:
it keeps the other optimizations enabled and changes only constraint solving.
Positions, velocities, conservative forces, constraint forces, pressure and
all three energy diagnostics match the original baseline exactly in all ten
stored frames. Neighbor-build flags can differ because LJ-free particles no
longer trigger rebuilding that model's neighbor list.

A separate 50-step water run, including measurement/checkpoint overhead,
decreased from 152.55 to 33.42 seconds. It retained the same maximum distance
error, 8.17e-13 Angstrom, final temperature, 300.85 K, and maximum extended
energy drift per atom, 4.35e-5 kcal/mol. Restart from step 25 reproduced all
remaining state and pressure/energy diagnostics exactly.
All arrays and physical metadata in its step-25 checkpoint also match the
checkpoint written by the pre-optimization engine exactly.

The batch solver keeps dependent Gauss-Seidel projections in their original
order, and groups independent clusters for pivoted elimination. Three-term
sums, scalar floating-power rounding and force/virial accumulation order
are retained. Small systems, large connected clusters and tilted cells keep
the scalar solver. Long, highly coupled constrained networks still need
additional optimization; the measurements above concern small molecules.

## Solvated peptide force field

The native CHARMM benchmark imports the unchanged 2004-atom peptide data
file: 1365 bonds, 786 angles, 207 torsions and 12 impropers. It runs native
energy-switched LJ, Urey-Bradley angles, weighted 1-4 LJ/Coulomb interactions,
harmonic impropers and PPPM. Both engines use flexible NVE dynamics in this
comparison, at a 0.1 fs timestep for 11 frames.

| Observable | Raw maximum difference from LAMMPS |
| --- | --- |
| Position | 5.03e-9 Angstrom |
| Velocity | 1.38e-7 Angstrom/fs |
| Force component | 0.01074 kcal/mol/Angstrom |
| Whole-system potential energy | 0.01224 kcal/mol |
| Pressure component | 0.01431 atm |

At steps 9 and 10, one improper enters LAMMPS's sine-clipping region. The
native harmonic improper retains the energy gradient there; the legacy
reference clips its force. The erfc polynomial and rounded Gaussian constant
also differ from the native exact-library evaluation.

The benchmark separately evaluates all native forces at each reference
coordinate set and independently diagnoses those numerical differences.
Across all 11 frames, remaining energy/force/pressure residuals are
6.94e-9 kcal/mol, 9.41e-9 kcal/mol/Angstrom and 2.31e-7 atm. Raw errors are
preserved in `peptide.json`; neither trajectory is altered to match the
other's numerical conventions. Native checkpoint continuation is exact.
The recorded elapsed time includes these additional validation calculations.

Permanent tests independently check force/energy gradients, all six cell
derivatives, switch continuity, near-planar improper gradients, multiple
Fourier terms on a quartet, zero 1-4 coefficients, source coefficient
conversion, scalar/array agreement and exact restart. Short comparisons do
not establish equilibrium protein or solvent properties.

The source and installed-wheel suites pass 175 tests. Without third-party packages, 91 tests
pass and 84 array-dependent cases skip. Eleven older single-node checkpoint
format cases still continue exactly.

## Reproduction

Generate the self-contained water run file as described in
[system import](../../../docs/system-import.md). Then, from the repository root:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/constraint_batches.py --input rigid-water/rigid-water.json \
  --out scalar --steps 10 --repeats 3 --scalar-reference
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/constraint_batches.py --input rigid-water/rigid-water.json \
  --out batched --steps 10 --repeats 3 --compare scalar/frames.npz
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charmm_peptide --lmp /path/to/lmp \
  --data /path/to/lammps/examples/peptide/data.peptide --out peptide
python3 -m unittest discover -s tests -v
```

To compare two installations, invoke `constraint_batches.py` by absolute
path from a neutral directory, selecting each installation with PYTHONPATH.
The benchmark records the imported package location and kernel hashes.

[CHARMM definitions and intentional differences](../../../docs/charmm.md)
