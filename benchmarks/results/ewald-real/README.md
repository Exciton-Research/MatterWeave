# Real-space screened electrostatic validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.ewald_real --lmp /path/to/lmp \
  --out /tmp/ewald-real-reproduction
```

results.json records the parent revision and executable hash. The unchanged
KSPACE/DIPOLE/ASPHERE/MOLECULE build uses kspace_style zero with explicit
splitting to isolate the real pair law. Source inputs, full-precision dumps
and screen output remain beside native inputs and complete checkpoints.

Sixty matched static source configurations cross point charge/body multipole
laws, weights, splitting parameters, dielectric and two cells. Body controls
use positive weights; point controls include zero weight. Separate native
trajectories for these configurations provide nine frames and a complete
checkpoint each. These are not claimed as source trajectory comparisons.
Maximum errors are 1.332e-8 energy, 1.314e-8 force, 8.429e-9 torque and
2.737e-11 pressure, reflecting the source polynomial versus native
library/series screening convention.

Forty-eight complete full/real/reciprocal decompositions cross both models,
three weights, two splitting parameters, two dielectrics and two cells.
All energy, force, torque and nine-virial partitions agree within 1.527e-16.
The selected physical connections fit inside the real cutoff; the benchmark
does not claim that a finite-cutoff bare correction replaces the full native
Ewald graph correction outside that cutoff.

Twelve Cartesian/orientation/cell derivative controls cover both models,
three weights and two splitting values. All nine mechanical work components
are checked with proper coordinate/body canonicalization. Maximum errors
are 2.863e-12 force, 9.503e-13 torque and 4.601e-12 virial.

Independent dimensional limits use a normalized 100-digit small-argument
oracle and a separate 1250-digit entire error-function series for a large
screening tail. The latter retains a finite result after the standalone
float erfc value underflows. Coincident fully corrected charge and moment
centers have finite analytic limits, including mixed forces and body
torques. A coincident-body trajectory also restarts exactly.

Two actual source audits preserve the zero-weight dipole energy discrepancy.
Source reports energy zero at the base and both displaced configurations,
yet force_x=0.006429186118922815. Native energy is 0.03595629525183804 and
force_x=0.0064291859371079585, agreeing with its energy derivative within
3.403e-13. Source pair_lj_cut_dipole_long guards the energy branch with
factor_coul>0 although its zero-weight correction forces/torques remain
nonzero. The same branch shape occurs in the OPENMP variant. Parent source
was not changed, and these energies are excluded from normal agreement gates.

Twelve additional native NVE/NVT/NPT controls cross both geometries and zero
or partial weights. Point drag also exercises cached velocity-dependent
force phase. Two deleted-input protocols check interior and duplicate
boundary frames. All 81 complete physical checkpoint continuations are exact.
CLI and package-wide results are in cli/*/verification.json and validation.json.

The complete source and installed-wheel suites each passed 2,206 tests
(482.184 s and 502.231 s). The standard-library suite passed in 67.171 s
with 708 NumPy-dependent skips. Focused coverage passed 225 tests, all eleven
historic checkpoints loaded, and style and parent whitespace checks passed.
