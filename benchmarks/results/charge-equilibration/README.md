# Native point and shielded QEq

Measured with Python 3.14.4, NumPy 2.5.5 and LAMMPS 22 Jul 2025 Update 4.
LAMMPS is an external validation executable; MatterWeave runs its own native
solver and analytic forces. [Raw results](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charge_equilibration --lmp /path/to/lmp \
  --out charge-results
python3 -m unittest tests.test_qeq -v
```

The benchmark generates deterministic two-species systems. Each model is
checked on a 64-particle, 31-frame NVE trajectory, a triclinic 64-particle
snapshot, and an orthorhombic 216-particle snapshot. The 512-particle timing
cases measure a complete cold charge solve, energy, forces and virial in
each of three trials. The solver uses the standard library in all cases.

| Model | Largest charge difference | Largest force difference | Largest total potential-energy difference | Exact midpoint restart |
| --- | ---: | ---: | ---: | --- |
| Point | 1.07e-13 | 1.23e-15 | 4.72e-15 | Yes |
| Shielded | 8.75e-14 | 2.14e-14 | 8.00e-15 | Yes |

Trajectory positions match exactly; velocity differences are at most
2.23e-16. Triclinic reference coordinate conversion introduces at most
4.45e-15 in position. All six pressure components are compared. Units
are the consistent reduced units of the generated inputs.

Native total potential energy includes the atomic self energy
`sum(chi*q+eta*q*q/2)`. The benchmark adds that exact expression to LAMMPS's
pair energy. The generic LAMMPS QEq fix does not add it itself. No offset is
fitted. Shielded forces use matched LAMMPS `coul/shield` coefficients and
one molecule per atom to include every pair; `dielectric=1/14.4` matches
the `fix qeq/shielded` numerical coupling in LJ units. The native factored
taper and LAMMPS polynomial agree within the recorded floating-point errors.

The exact dimer solution has a charge error of 1.74e-18 and zero energy
error. The shielded trajectory's maximum energy drift per particle is
1.44e-13 over 30 steps of 0.002. Point QEq uses a hard cutoff and the tested
trajectory crosses it: its maximum energy change per particle is 2.17e-6,
with matched native/reference trajectories. This cutoff jump must not be
interpreted as smooth energy-conserving dynamics.

For 512 particles, the median complete evaluation is 0.309 s for point
and 0.310 s for shielded. These timings describe this Python reference
implementation and machine, not LAMMPS-equivalent throughput. Converged
stationarity residuals are 5.29e-14 and 3.13e-13, with zero summed charge.

Tests separately check an independent dense constrained solve, fixed
external charges and nonzero group charge, energy gradients and six cell
derivatives, special-bond weights, overlap/cutoff behavior, instability,
nonconvergence, charge propagation through minimization, scalar/array
agreement, NVE/NVT/NPT/Langevin exact restart, protocol stages, CLI charge
dumps and checkpoint preservation after failure.

This validation covers point/shielded self-consistent electrostatics, not
full reactive force fields. [Conventions and remaining limits](../../../docs/charge-equilibration.md)
