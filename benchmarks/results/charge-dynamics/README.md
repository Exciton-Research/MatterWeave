# Fictitious-mass charge dynamics controls

Reproduce from the package root with NumPy and serial LAMMPS including
QEQ, LEPTON, MANYBODY, REAXFF and INTERLAYER, revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/charge_dynamics.py --lmp /path/to/lmp \
  --potentials benchmarks/results/charge-dynamics --out /tmp/mw-charge-dynamics
```

Unchanged published coefficient-file SHA256 values are recorded in
`results.json`. The archive retains four source oscillator trajectories
(1604 frames), four source damped charge-minimum controls, 18 sampled
material states, individual energies for 216 charge-gradient probes and
136 exact continuation checkpoints. The driver regenerates charge-probe
source inputs; representative source inputs/dumps and probe JSON values
are retained here. Checkpoints embed all nested energy parameters,
fictitious masses and charge velocities.

An independent neutral/charged dimer leaves one charge coordinate with
mass M1+M2 and an explicit quadratic potential. Source Lepton NVE uses
an equivalent pair reduced mass and that exact potential. Maximum source
charge/rate/energy differences are `8.47e-15` / `6.38e-14` / `2.16e-15`.
Analytic charge-error refinement ratios span `4.000003` to `4.000137`;
Hamiltonian-drift ratios span `3.999624` to `4.000008`. Source
`qeq/dynamic` reaches the independent minima within `3.08e-12` but
performs a damped inner solve, so its iterations are not compared as
the same physical trajectory.

Six coupled QEq/COMB/ReaxFF/reactive-polarization systems have accounted
instantaneous energy and charge-gradient differences below
`1.61e-12` / `8.38e-9`. Source energies include explicit analytic atomic
self-energy where the source pair omits it, the independently measured
COMB lookup/shift correction, and independent dense Cartesian dipole
energy for the polar case. Full Hamiltonian refinements give ratios
`3.99946` through `4.00546`.

All 136 continuations preserve exact charge phase and thermodynamics.
Of these, 126 span six energy families, point/sphere/ellipsoid state and
seven nuclear ensemble choices. Nuclear temperature and pressure
exclude the fictitious charge kinetic energy; total NVE/extended energy
includes it. Version 26 metadata retains the underlying finite-particle
and ensemble format as well as complete charge phase state.

[Hamiltonian, units, constraints and supported scope](../../../docs/charge-dynamics.md)
