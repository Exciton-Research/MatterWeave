# Charged dipolar slab validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.charged_dipole_slabs --lmp /path/to/lmp --out /tmp/charged-slabs
python3 -m unittest tests.test_charged_dipole_slab -v
```

[results.json](results.json) records eight positive/negative-charge,
orthogonal/xy-tilted, direct/mesh cases and six exact NVE/NVT/xy-pressure
continuations. The reference combines unchanged source fully periodic
Ewald in the vacuum-extended cell with a separately computed slab correction
from finite point-charge representations of the permanent dipoles. Source
Ewald/disp itself rejects charged dipolar slabs; these results do not claim
otherwise. The source is LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, serial KSPACE/DIPOLE.

Across all cases, maximum corrected energy, force, torque and physical-volume
pressure differences are respectively 1.11e-11, 1.93e-10, 4.95e-12 and
4.29e-13 in reduced units. Mesh cases retain reciprocal-grid approximation
error. Source erfc and background-virial differences are accounted for
separately from the point-charge slab oracle.

All six physical/extended-energy trajectories converge at second order in
timestep and continue exactly from checkpoints. Tests additionally check
the finite-charge correction, relaxed coordinate/orientation derivatives,
all allowed normal/xy affine work, whole-system translation invariance,
force/torque balance, mixed-only decomposition and ik total force.
[Equations and reference limits](../../../docs/charged-dipole-slabs.md).
