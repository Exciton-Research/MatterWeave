# Reciprocal charge/dipole validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.reciprocal_dipoles --lmp /path/to/lmp \
  --out /tmp/reciprocal-dipole-reproduction
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/results/reciprocal-dipoles/full-solver-snapshots.py --check
```

results.json records the parent revision and executable hash. Source used
the unchanged KSPACE/ASPHERE/DIPOLE/MOLECULE build. Actual source inputs,
hybrid sphere/dipole data, full-precision force/torque dumps and screen
output remain beside native inputs and complete body checkpoints. The
snapshot command checks all 64 full dipolar Ewald/PPPM energy, force,
torque, nine-virial and parameter snapshots captured before extracting
the real-space hook. They remain byte exact in the recorded Python
3.14.4/NumPy 2.5.5 runtime; cross-platform rounding can differ.

Thirty-two matched static source controls use pair zero/coul and cross
pure-dipole Ewald, pure-dipole PPPM, neutral mixed-charge PPPM and charged
mixed PPPM, two dielectric values, two moment scales and two orientations.
Source Ewald/dipole rejects charges, and both source dipole solvers reject
tilted cells. Source PPPM/dipole also rejects analytic differentiation.
Source controls therefore use their supported orthorhombic direct/ik modes
with order seven for meshes. Native tilted/analytic behavior has separate
independent checks. Each matched configuration also generates a separate
nine-frame native body trajectory and checkpoint; these are not claimed
to be source trajectory comparisons.

Maximum absolute errors are 3.609e-16 energy, 5.552e-17 force, 3.296e-16
torque and 7.387e-19 corrected pressure. Raw pressure discrepancy reaches
1.316e-7 in charged controls because source omits the background cell work.
The known background term is added to all three diagonal source virials
before comparing pressure; raw pressure remains in every record.

Twenty-four independent screened-pair decompositions check omitted energy,
center forces, body torques and all nine virials. Maximum discrepancy is
3.886e-16. Unused cutoff changes leave output exactly invariant, and
mixed-only/charge recomposition recovers the complete reciprocal result.
Four one-site 100-digit shell checks include charge and dipole self energies,
with and without the charge-only channel.

Eight derivative controls cover direct and analytic mesh, periodic/slab
geometry and neutral/nonneutral charges. Maximum errors are 4.882e-13
force, 6.284e-13 torque and 1.930e-12 cell work. Periodic cells check all
nine independent strains, including the distinct upper/lower shear terms.
General deformations are canonicalized while rotating body frames and
coordinates together. Slabs check their four admitted strains; charged
slab forces and torques retain the complete intrinsic density moment.

Eighteen additional native NVE/NVT/NPT controls span all three solver modes
and both geometries. Supported orthorhombic NPT controls hold physical slab
height fixed under xy pressure control. Two deleted-input protocols cover
both boundary frames, and two coincident-density controls retain finite
self energy with exactly zero force and torque. All sixty complete native
physical translation/rotation/force/torque checkpoint continuations are exact.

CLI checks cover direct and mesh body inputs. Source and installed-wheel
CSV/extended XYZ bytes match within each scalar/NumPy backend; numeric
scalar/NumPy columns agree within 4e-14 absolute. Original CLI input copies
are deleted before resuming step 13 through step 16. Complete position,
velocity, charge, quaternion, angular momentum, force, torque and reciprocal
settings match uninterrupted execution exactly. See cli/*/verification.json
and validation.json for final package-wide results.

All 2195 source tests passed in 370.564 seconds and all 2195 installed-wheel
tests passed in 369.482 seconds. The standard-library suite passed in
66.573 seconds with 705 NumPy-dependent skips. All 214 focused tests, eleven
historical checkpoint cases, both examples, scoped style and parent
repository whitespace checks passed.
