# Native FFT dipoles and neutral dipolar slabs

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.polar_electrostatics --lmp /path/to/lmp --out /tmp/polar-results
python3 -m unittest tests.test_dipole_mesh tests.test_dipole_slab -v
```

The unchanged reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE/DIPOLE enabled.
It uses `lj/cut/dipole/long` with converged `ewald/disp/dipole`.
[results.json](results.json) records 44 comparisons and 140 snapshots,
covering 27-body mixed, pure-dipolar, charge-only and charged-background
cells, two mesh sizes and both force modes, orthogonal/tilted cells,
four-body neutral slabs, molecular weights, and NVE/NVT trajectories.
Sixteen source-comparison trajectories and three native energy-convergence
trajectories retain exact checkpoint continuation.

| Model | Energy | Force | Torque | Pressure |
| --- | ---: | ---: | ---: | ---: |
| Direct Ewald | 1.45e-14 | 4.73e-15 | 6.12e-16 | 1.12e-15 |
| Mesh, all recorded grids | 1.61e-7 | 5.90e-8 | 4.53e-9 | 4.07e-10 |
| Mesh, finer grids | 6.33e-10 | 7.82e-10 | 4.74e-11 | 1.39e-12 |

These are maximum absolute same-state differences after accounting for
known source formulas, in reduced units. Coarser mesh cases use 24^3;
the finer row includes 40^3 and 32x32x48, at assignment order eight.
The source direct solver supplies the mesh reference; the native mesh is
not intended to reproduce a source PPPM discretization exactly.

Raw differences remain in the JSON: mesh energy differences reach 1.58e-7,
forces 5.90e-8, torques 4.38e-9 and pressure 1.07e-5. Source real kernels
use an erfc polynomial. Source `ewald/disp` reverses its background
diagonal virial sign and omits slab cell work. The separate same-state
comparison corrects those documented terms without changing the source
executable. Native pressure retains the energy derivatives and uses the
physical volume. Native body integration and source sphere DLM differ
at finite timestep; raw trajectory differences are retained.

## Independent checks

The conducting cubic single-dipole lattice has analytic energy
`-2*pi*|mu|^2/(3*V)`. With real self images retained, the mesh converges:

| Mesh | Energy error | Force error | Torque error |
| --- | ---: | ---: | ---: |
| 12^3 | 1.063e-8 | 2.217e-7 | 1.415e-8 |
| 24^3 | 9.449e-12 | 7.984e-10 | 4.964e-11 |
| 40^3 | 2.448e-12 | 3.844e-11 | 4.498e-13 |

Halving dt from .002 to .001 over the same duration reduces physical or
extended-energy drift by approximately four in each recorded slab run:

| Ensemble | dt=.002 | dt=.001 |
| --- | ---: | ---: |
| NVE | 2.85e-13 | 7.12e-14 |
| NVT | 3.51e-8 | 8.77e-9 |
| Coupled xy NPT | 2.23e-9 | 5.56e-10 |

Unit tests differentiate Cartesian positions, body rotations and all nine
periodic cell-work components, including lower shear. They check analytic
neutral-slab energy/force/torque/work corrections, allowed slab affine
derivatives, charge-only reduction, separate charge-solver composition,
large-charge mixed-only linearity, ik total force, primitive-cell self
images, inherited molecular topology, invalid geometry, all existing
body ensembles and protocol continuation after deleting the input.

The direct reciprocal-loop extraction was checked against the prior
installed wheel: 20 neutral/background and complete/mixed-only trajectory
frames have identical serialized floating-point values. Their common
SHA-256 is `29029f7c003644da9fe0ef19ba6b8a8307e4191678aefc2f8ad00a00545a147c`.

## Bounded timing measurement

For the recorded 27-body pure-dipole configuration, median complete
energy/force/torque/virial evaluation over three samples took .4083 s
with direct kmax=12, versus .00675 s with a 32^3 order-eight mesh,
approximately 60.5 times faster. Both use the same reference real-pair
search. These timings concern this configuration, reciprocal range,
grid, machine and thread settings; they do not establish large-system
throughput or MPI scaling. Raw samples are in the JSON.

[Equations, parameters and remaining limits](../../../docs/polar-mesh.md).

All 536 source and separately installed-wheel tests pass. The
standard-library run passes with 234 NumPy-dependent skips. Eleven
historical checkpoint checks and parent whitespace checks pass. The
21-frame example continues exactly through the installed CLI, and both
dipolar slab solvers resume staged runs after deleting their input.
