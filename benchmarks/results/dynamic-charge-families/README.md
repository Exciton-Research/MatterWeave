# Additional finite-inertia charge Hamiltonians

Completed with unchanged LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), serial
KSPACE/EXTRA-PAIR/QEQ/REAXFF/LEPTON, Python 3.14.4 and NumPy 2.5.5.
No LAMMPS executable is needed by MatterWeave at runtime.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/dynamic_charge_families.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/charge-family-results
```

Thirteen controls cover QTPIE and relative QEq with uniform fields,
Streitz Wolf/DSF, Slater cut/Wolf/DSF, CTIP inside and crossing its soft
charge bounds, and charged Ewald/analytic FFT periodic/slab functionals.
Each constrained dimer has one charge coordinate with mass `M1+M2`.
Independent manual expressions give the short-range charge Hamiltonian;
unchanged source Ewald energy samples give the lattice coefficients.
The same one-coordinate Hamiltonian is encoded as a source Lepton NVE
pair. CTIP retains explicit piecewise-quadratic penalties, including
both crossed bounds. Native nuclei have mass `1e30` only in these
fixed-geometry oscillator controls. Separate continuations use ordinary
moving nuclear masses.

| Measurement | Maximum observed difference |
| --- | ---: |
| Charge, 2093 matched source oscillator frames | 1.90e-14 |
| Charge velocity | 4.30e-13 |
| Potential energy | 4.84e-13 |
| Fictitious charge kinetic energy | 1.94e-13 |
| Independent/source fixed-phase energy, 39 sampled states | 4.84e-13 |
| Neutral source Slater/QTPIE/relative-QEq minimum, 5 controls | 1.12e-16 |

For the twelve harmonic controls, the analytic curve is
`q(t)=qstar+(q0-qstar)*cos(omega*t)+qdot0*sin(omega*t)/omega`, with
`qstar=-b/(2*a)` and `omega=sqrt(2*a/(M1+M2))` for `U=a*q^2+b*q+c`.
Halving dt from `.002` to `.001` to `.0005` over duration `.08`
gives second-order charge errors. Full charge-Hamiltonian drift ratios
range from `3.9501798` to `4.0002596`, including the CTIP bound crossing.
The crossing charge ranges from `2.2` down to `1.9792088255`; its second
site crosses the lower bound as well. No clipping or velocity reset is
used.

All 130 continuations are exact: 13 oscillators plus 117 moving-nucleus
point/sphere/ellipsoid runs under NVE, NVT and selected-axis NPT. Every
phase, mechanical, energy, pressure and cell field compared by the
driver agrees exactly after restart. Checkpoints include both complete
energy models and all charge velocities.

Streitz source pair energies match the conservative native energy.
CTIP's polynomial-erfc difference is explicitly removed using its
analytic expression. Lattice source energies receive their complete
atomic self energy and the analytic real-space polynomial-erfc correction;
FFT discretization differences remain visible. Each source pair-energy
directory retains `energy.json` with raw energy, correction and accounted
energy. Overlap and Slater charge fixes supply neutral equilibrium
controls only: they impose zero selected charge and do not define the
present physical finite-inertia trajectory. Their complete native
energies and conservative force differences are documented in the
[feature conventions](../../../docs/dynamic-charge-families.md).

`results.json` retains individual errors, refinements, source oscillator
expressions, analytic errors and continuation records. Source input decks,
dumps, oscillator thermo rows, source minimum controls, both unchanged
force fields and all 130 checkpoints are included. Original potential
SHA256:

- `AlO.streitz`: `6e502e02bb7ebf1e69a1e70fab6bed6f5c5def67ca41e0ced0c3e74f367714e2`
- `NiO.ctip`: `ef8503f01f681a48219ddebfb48b28f3c430da57c37fe730560ebb3335a3b7a9`
