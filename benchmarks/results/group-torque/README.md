# Collective group-torque validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [force field, projection and phase conventions](../../../docs/group-torque.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.group_torque_drive \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/group-torque
```

[results.json](results.json) records 360 unchanged-source controls and
21960 matched frames. A line, triangle, rectangle, tetrahedron and irregular
cloud span zero/axial/general initial rotation, constant/step-dependent
torque, equal/unequal masses, full/half groups and NVE/NVT/selected-axis NPT.
Selected groups include singletons, exactly singular two-owner groups
and full-rank orbital inertia. The source's optional fictitious energy
stays disabled; native reports zero drive energy and no conserved extended
energy. Global pressure excludes this external force field in both engines.

Maximum force/position/velocity differences are 2.748e-15, 4.441e-14 and
1.943e-15. Pressure differs by at most 2.386e-18 and cell lengths agree
exactly. The pilot is retained separately and does not increase these totals.

Ninety-six independent diagonal-inertia Euler calculations span rectangle
dimensions, masses, initial rotation, requested torque and orientation.
They include the gyroscopic correction and centripetal forces. Largest
force/torque errors are 3.331e-16/9.160e-16. Tests additionally check analytic
dimer acceleration and power, zero-torque centripetal motion, inaccessible
singular directions, unwrapped translations, velocity boosts, permutation
consistency and independence of intrinsic particle spin.

There are 385 exact continuations: all 360 source-matched paths, twenty-four
additional point/sphere/body paths and a deleted-input protocol. The extra
paths cover NVE, NVT, Langevin, isotropic/aniso/triclinic/stress NPT and
selected-axis NPT. Restart checks include body quaternions and angular
momenta along with center forces, positions, velocities, spin, pressure,
cell and cached force phase. The NVE/NVT protocol emits 26 frames and
retains its step-dependent torque parameters across the stage transition.
Source inputs, screens, dumps, native checkpoints and summary records
are retained. No parent LAMMPS source was modified.

Source and native differ in their near-singular inertia cutoff and solve
selection; these controls use well-conditioned or exactly singular groups.
Native uses an explicit relative eigen_tolerance. Package validation also checks that the existing group_torque analysis
function remains callable and that the wheel contains the separate
group_torque_drive module.
