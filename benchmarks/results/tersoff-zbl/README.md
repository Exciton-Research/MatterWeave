# Screened nuclear bond-order validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.tersoff_zbl --lmp /path/to/lmp \
  --potential /path/to/lammps/potentials/SiC.tersoff.zbl --out /tmp/tersoff-zbl
python3 -m unittest tests.test_tersoff_zbl -v
```

[results.json](results.json) records 25 controls, 97 snapshots, twelve
exact dynamic continuations and thirteen checkpoint snapshot round trips.
The unchanged serial reference is LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, 13 Nov 2026, with MANYBODY.
The distributed SiC fit is identified by its SHA256. Pure Si, pure C,
unlike pairs and an aliased-type mixed cluster sample short nuclear
repulsion, the blend region and the covalent cutoff. Dynamics cover
NVE/NVT/selected-axis NPT with explicitly matched metal-unit conversions.

Maximum absolute differences are 1.78e-15 in position, 9.10e-13 in force,
2.28e-13 in energy, 8.68e-19 in kinetic energy, 1.00e-15 in pressure and
zero in cell entries. Independent dimer energy/force/work formulas and
Cartesian/cell derivatives also pass. At fixed duration 8e-5, halving
the timestep reduces both NVE and extended-NPT energy drift by four.
Model and checkpoint files contain all native coefficients.
[Equations, constants and scope](../../../docs/tersoff-zbl.md).
