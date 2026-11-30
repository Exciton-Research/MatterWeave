# Reciprocal-only electrostatic validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.reciprocal_only --lmp /path/to/lmp \
  --out /tmp/reciprocal-reproduction
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/results/reciprocal-only/full-solver-snapshots.py --check
```

results.json records the parent revision and executable hash. The reference
used the unchanged KSPACE/MOLECULE/ASPHERE/DIPOLE build. Source inputs,
full-precision dumps and screen output remain beside native inputs and
complete checkpoints. The snapshot command compares all 64 archived full
Ewald/PPPM energy, force, virial and metadata snapshots, captured before
adding the direct real-space hook. They remain byte exact in the recorded
Python 3.14.4/NumPy 2.5.5 runtime. Cross-platform rounding can differ.

Forty-eight matched source controls (240 frames) cross direct Ewald and
analytic/ik FFT contributions, periodic/slab geometry, neutral/nonneutral
charges, two cells and two molecular weight settings. Source uses pair
zero/coul. No real-space erfc approximation is involved. Native and source
include self and background energies; native also includes the consistent
background and slab cell-work tensors that source omits. Raw and corrected
pressure discrepancies are both retained.

Direct source agreement reaches 6.107e-16 force, 9.993e-16 energy and
4.175e-18 corrected pressure. Analytic mesh maxima are 4.664e-8 force,
1.935e-9 energy and 5.390e-11 corrected pressure. ik mesh maxima are
1.612e-10 force, 1.590e-10 energy and 8.926e-13 corrected pressure. Largest
position and velocity differences over all matched trajectories are
2.054e-15 and 1.025e-11. Maximum raw pressure disagreement is 2.221e-4;
the known background/slab cell-work correction is reported explicitly.

Matched source PPPM controls use assignment order seven, the source maximum.
Native order eight has separate independent checks. Native analytic tilted
or slab cases use converged source Ewald references: source PPPM rejects
analytic tilted cells, and actual source analytic slab forces have the
separate scaling problem audited below. Every record states its source
solver. These modes are not presented as direct source PPPM agreement.

Twenty-four independent decompositions check full-minus-reciprocal energy,
forces and virials against explicit erfc pair formulas, without calling the
native real-space kernel. Maximum discrepancy is 2.054e-15. Results are also
exactly invariant under changing the unused cutoff at fixed splitting and
resolution. Two closed 100-digit Fourier-shell controls cover opposite
half-cell sites and a single charge with self/background energy.

Eight Cartesian/cell derivative controls cover direct and analytic mesh,
periodic/slab cells and neutral/nonneutral charges. Largest force and virial
discrepancies are 2.726e-11 and 3.407e-11. Slabs check their four allowed cell
strains (xx, yy, zz, xy); periodic cells check all six restricted-cell strains.
Eighteen additional native NVE/NVT/NPT controls cover both geometries and all
three solver modes. NPT controls use supported orthorhombic cells, with xy
pressure control holding slab height fixed. Two deleted-input protocols
exercise both boundary frames, and two coincident opposite-charge controls
retain finite self energy with exactly zero force. All 76 complete native
physical checkpoint continuations are exact.

Two actual source analytic-slab audits compare force against central
finite differences of source mesh energy. In the neutral control source
force_z=0.3735132655669466 but its negative energy gradient is
0.14611327633362592; native force_z=0.14611327634486. The charged control
source force-gradient error is 0.05123113442373095 while the native error is
1.639e-11. Source fieldforce_ad scales the z derivative with
nz_pppm/physical_z, although charge assignment and the Green function use
the padded slab height. Subtracting the analytic slab force, rescaling the
remaining mesh z force by the slab factor, and restoring the slab force
reduces maximum discrepancies below 1.614e-8. Actual source inputs, base and
perturbed energy runs are preserved in source-ad-slab-False/True. This
source behavior remains separate from normal agreement controls.

CLI checks cover both direct and mesh inputs. Source and installed-wheel
CSV/extended XYZ bytes match within each scalar/NumPy backend; scalar and
NumPy numeric columns agree within 4e-14 absolute. Copies of the original
CLI inputs are deleted after the uninterrupted run. Step 13 then resumes
through step 16 with exact physical/charge state and all reciprocal settings
in source and installed executions. See cli/*/verification.json and
validation.json for final package-wide results.

All 2186 source tests passed in 467.669 seconds and all 2186 installed-wheel
tests passed in 385.322 seconds. The standard-library suite passed in
68.426 seconds with 702 NumPy-dependent skips. All 205 focused tests, eleven
historical checkpoint cases, both examples, scoped style and parent
repository whitespace checks passed. Parent tracked files remain clean.
