# Self-propulsion validation archive

Source revision: 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026).
[Equations, conventions and supported modes](../../../docs/self-propulsion.md).

Build an unchanged source reference with BROWNIAN, ASPHERE and DIPOLE enabled
using out-of-source CMake, then run:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.self_propulsion \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 336 matched source controls and 3024
frames: all four shapes in velocity mode, finite-body/mixed quaternion
selection, point fixed dipoles, orthogonal/skew cells, selected/all owners,
negative/zero/positive magnitudes, both virial settings and two timesteps.
Positions, velocities, forces, potential energy and pressure are compared.
Quaternion source controls have static, nonidentity orientations. Native
rotating-body controls below do not assume identical source rotor schemes.

Source fix propel/self stores F_x*r_y etc. while native stores r_x*F_y.
Only this explicit active shear contribution is converted for full-tensor
comparison; source raw kinetic pressure, diagonal moments and scalar
pressure remain untouched. Every conversion and native observation is
saved in native.json beside the unchanged source deck, data, screen and
owner dump. Raw source pressure remains in screen.txt. Each trajectory
has a complete exact native checkpoint tail.

Measured maximum errors are:

- max_position: 8.8817841970012523e-16
- max_velocity: 0
- max_force: 1.3877787807814457e-17
- max_energy: 0
- max_pressure_after_convention_conversion: 2.1684043449710089e-19

Sixty independent checks include 36 100-digit velocity/vector/rotation and
signed-power calculations and 24 closed accelerated-flight solutions.
Their maximum force/power-relative/closed-flight errors are
5.5511151231257827e-17 / 2.0446936486553369e-16 / 3.4416913763379853e-15.

Another 102 native controls cover every available shape/mode/ensemble
combination, native body-frame dipoles, three constrained baths, dynamic
charge, active MDR and a deleted-input absolute-region protocol. The
protocol also agrees with a separate scalar absolute-clock calculation
across a non-aligned stage boundary and changing dt. These runs contain
943 frames. All 438 continuations are exact, including contact memory,
charge phase, body phase, pressure and cached velocity-dependent forces.
Externally driven extended-energy reporting is explicitly disabled.

Two successful actual source range audits are counted separately. A
velocity (1e308,1e308,1e308) yields a zero source active force after its raw
squared norm overflows; native returns (1,1,1)/sqrt(3). A body direction
(1e308,1e308,0) likewise yields zero source force while native returns
(1,1,0)/sqrt(2). Ordinary box/coordinate/mass values isolate direction
normalization. These are snapshot-force audits, not claims that the huge
velocity has representable kinetic energy. The KOKKOS source shares the
raw squared-speed reduction; it was inspected but not run.

All raw source and native evidence is retained. Source was configured in
an existing development build, so enabling packages recompiles source
objects without changing tracked parent files. Original earlier reference
executables remain available separately. Native exploratory independent/
ensemble checks remain under build/self-propulsion-native-probe and the
extra phase checks under build/self-propulsion-extra-probe.

Final regression validation: all 1970 tests pass from source (405.365 s)
and the installed wheel (417.570 s). The standard-library run passes all
1970 tests with 567 array-dependent skips (66.525 s). All 26 focused tests,
11 historical checkpoints, scoped style and global whitespace checks pass.
[CLI evidence](cli/verification.json) records identical CSV and physical
state/force rows, identical source/wheel trajectory bytes and exact step-13
continuation through step 16. Scalar and NumPy stress differ by at most
2 ULP (6.776263578034403e-21) from pressure accumulation order; these raw
headers remain available. The earlier overly strict all-byte comparison
and its failure log remain in build/self-propulsion-before-pressure-reduction-*.
