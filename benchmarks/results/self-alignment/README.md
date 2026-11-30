# Self-alignment validation archive

Source revision: 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026).
[Equations, scope and numerical conventions](../../../docs/self-alignment.md).
Use an unchanged CMake reference with BROWNIAN, ASPHERE and DIPOLE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.self_alignment \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 240 source controls and 1320 force
states: dipole spheres/bodies/mixed systems and quaternion bodies/mixed
systems, selected/all finite owners, both cell geometries, signed/zero
couplings, scaled directions and static/dynamic states. Every source
input, screen, owner trace and native-on-source force observation remains
available. Actual source orientations and velocities define each comparison;
source rotor integration paths are not compared to native paths. Dipole
vectors are fixed world inputs in these matched controls. Source qvector
normalization uses its ordinary arithmetic and native keeps scaled raw
input directions. Maximum torque-law difference: 8.6736173798840355e-19.
No center force, potential energy or force virial is introduced.

Forty-eight independent controls include 24 closed world-torque sphere
solutions and 24 100-digit nonlinear planar-body recurrences with the
actual initial quaternion defining the initial torque. Their observed
maxima are:

- velocity_error: 6.106226635438361e-16
- power_error: 4.3368086899420177e-19
- quaternion_error: 1.3877787807814457e-16
- momentum_error: 6.9388939039072284e-18

Sixty-two native controls cover all available finite shapes, world/body
vectors, quaternion modes and eight ensembles, combined with propulsion.
They also include constrained body NVE/NVT/Langevin, active MDR, dynamic
charges and a deleted-input absolute-region body protocol with changing
dt. Every protocol torque also agrees with an independent absolute-clock
snapshot evaluation. All 62 complete physical checkpoints are exact,
including spin/orientation, force/torque caches, contact/charge memory and
pressure. These runs contain 583 frames.

Three successful actual source audits retain raw nonfinite/zero output:
(1) a raw mu cross v overflows although the signed coupling makes the
final torque finite; (2) parallel overflowing cross terms produce source
NaN but cancel to zero natively; (3) a huge finite body direction produces
zero source torque after raw squared-norm overflow, while native retains
its normalized direction. Mu norms in the cross-product audits remain
finite. Huge-velocity audits are force snapshots, not finite-kinetic-energy
trajectory claims. Native combines complete rotated cross products before
rounding and retains finite results. Source outputs are never patched.

Exploratory source-state probes and independent rotor checks remain under
build/self-alignment-source-probe, with their log. The standalone draft
cross-product checks remain in build/self-alignment-draft-tests.log.
No parent LAMMPS source was modified.

Final regression validation: all 1980 tests pass from source (490.529 s)
and the independently installed wheel (615.524 s). The standard-library
run passes all 1980 tests with 570 array-dependent skips (67.317 s). All
34 focused tests, 11 historical checkpoints, scoped style and global
whitespace checks pass. [CLI evidence](cli/verification.json) records
identical CSV, source/wheel trajectory bytes and exact step-13 continuation
through step 16. Scalar positions, velocities, angular momenta and pressure
are exact; quaternion and force differences remain at most 2 ULP and 1 ULP
(2.168404344971009e-19 and 1.3552527156068805e-20) from rotor arithmetic.
The original stricter byte assertion and log remain under
build/self-alignment-before-rotor-rounding-*.
