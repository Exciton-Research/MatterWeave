# Explicit Drude Thole screening

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.drude_thole --lmp /path/to/lmp --out /tmp/drude-thole
python3 -m unittest tests.test_drude -v
```

[results.json](results.json) records 24 unchanged source controls, totaling
264 frames. The serial reference is LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` with DRUDE and MOLECULE.
Twelve snapshots cover six typed/weighted/charge/cutoff cases, each with
the correction alone and with a bare Coulomb overlay. Twelve complete
trajectories cover four cases and NVE/NVT/selected-axis NPT. Source
`fix drude` supplies inherited exclusions; source `fix adapt` sets pair
scales. Springs have zero rest length and matched harmonic conventions.

Maximum trajectory force difference is 2.53e-13, energy difference
1.07e-14, position difference 3.56e-15 and velocity difference 4.95e-15.
Same-state energy/force/pressure differences are below 2.78e-16,
5.33e-15 and 3.64e-18, respectively. The independent analytic correction
agrees in energy, force and work within 1.39e-17.

Three fixed-duration NVE refinements use `.0004,.0002,.0001` at duration
`.01`. Drift falls by four with each halving. All 15 dynamic/refinement
checkpoint continuations are exact and their NPZ files are included.
These controls use explicit particle degrees of freedom and ordinary
baths. They do not exercise a separate cold internal Drude thermostat.
[Equations and scope](../../../docs/drude-thole.md).
