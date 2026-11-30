# Shifted-force mutual and joint polarization

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.shifted_induced --lmp /path/to/lmp --out /tmp/shifted-induced
python3 -m unittest tests.test_shifted_induced -v
```

[results.json](results.json) records six independent source quadratic
minima, 20 source dimer trajectories and six body energy refinements.
The unchanged serial source is LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with DIPOLE and LEPTON.
Source fixed-dipole probes plus explicit atomic/polarization self-energies
reconstruct the complete quadratic. Typed cutoffs/scales, molecular
weights and primitive images containing only original type two are tested.
Maximum minimum-variable difference is 4.93e-17; energy, force and torque
differences are below 2.69e-17, 2.78e-17 and 3.47e-18, respectively.
The existing external-field source pressure transpose correction is
explicit; corrected pressure differences are below 2.17e-19.

Source Lepton dynamics use the exact eliminated isotropic dimer energy
for fixed/joint charges, three separations and NVE/NVT/selected-axis NPT.
Two additional NVE trajectories cross the cutoff. There are 280 matched
frames. Force differences are below 7.67e-15, position differences below
4.45e-15, charge-formula errors below 1.78e-15 and moment-formula errors
below 9.16e-16. Joint comparisons remove only the constant atomic asymptote
`-chi^2/eta=-.045`; recorded native energies retain that constant.

Six anisotropic body controls refine timestep `.004,.002,.001` at fixed
duration `.08`. Energy drift falls by four per halving. All 26 point/body
checkpoint continuations are exact; corresponding NPZ files are included.
[Equations and scope](../../../docs/shifted-induced.md).
