# Native slab electrostatics validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.slab_electrostatics --lmp /path/to/lmp --out /tmp/slab-results
python3 -m unittest tests.test_slab -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE enabled.
[results.json](results.json) records 30 source comparisons and 78 snapshots:
neutral and charged orthogonal/xy-tilted cells, factors 2/3/4, dielectric
scaling, molecular exclusions, direct sums, mesh analytic/ik forces and
NVE/NVT trajectories. Eight matched trajectories and two additional native
xy pressure trajectories continue exactly from checkpoints.

| Solver | Energy | Force | Pressure |
| --- | ---: | ---: | ---: |
| Direct Ewald | 1.15e-15 | 3.47e-15 | 2.11e-17 |
| Mesh versus source direct Ewald | 1.26e-9 | 2.24e-8 | 5.68e-11 |

These are maximum absolute same-state differences after accounting for the
source conventions below, in reduced units. Mesh results include the
remaining mesh approximation; dynamic cases use 24x24x32 and static cases
32x32x48, both at assignment order eight. These small systems establish
agreement for the recorded inputs, not performance or universal accuracy.

Raw source force differences reach 6.61e-8, energy differences 1.70e-7
and pressure differences 2.24e-4. All raw values remain in the JSON.
Source `coul/long` uses an erfc polynomial and rounded Gaussian prefactor.
Native uses the exact library functions. Source Ewald omits background
diagonal cell work, and source `slabcorr()` omits the slab cell-work tensor.
Native retains all these energy derivatives. The benchmark separately adds
those known corrections to the same source states. It does not alter the
reference executable. Native pressure uses the physical cell volume.
Source NPT trajectories are not treated as matched native pressure dynamics.

An independent two-site check isolates the known slab correction with
energy error 4.69e-17 and tests its analytic force. Over equal simulation
time, halving the NVE timestep from .002 to .001 reduces maximum energy
drift from 2.49e-9 to 6.23e-10 for both solvers, approximately a factor of
four. The native x/y pressure runs keep the open z length fixed and retain
exact energies, forces, positions, velocities, pressure and bath/piston
state across checkpoints.

Unit tests additionally cover Cartesian energy gradients, normal and xy
affine work, open-z real distances, a physical width shorter than the
cutoff, charged translation invariance, mesh convergence/momentum,
serial/NumPy agreement, inherited molecular weights, invalid geometry and
protocol continuation after deleting the original input. The physical
and numerical scope is documented in
[slab-electrostatics.md](../../../docs/slab-electrostatics.md).

All 526 tests pass from both the source checkout and an offline-built,
separately installed wheel. The standard-library-only run passes with
228 NumPy-dependent skips. Eleven historical checkpoint continuation
checks pass, as does the parent LAMMPS whitespace check. The example's
21 frames agree between serial and NumPy, its CLI continuation is exact,
and its dump retains the physical open-z bounds.
