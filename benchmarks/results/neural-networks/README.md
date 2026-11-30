# Atomic neural-network implementation controls

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.neural_network --lmp /path/to/lmp --out /tmp/neural-networks
python3 -m unittest tests.test_neural_network -v
```

The synthetic weights test implementation rather than material accuracy.
Twelve source Lepton comparisons cover a linear radial fluid and three
nonlinear tanh dimers under NVE/NVT/selected-axis NPT, with 132 snapshots
and 12 exact midpoint continuations. The unmodified serial reference is
revision `06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
These source functions are mathematically identical to the selected native
network energies; this is not direct source HDNNP-file validation.

Maximum differences are 5.33e-15 in position, 3.17e-15 in force, 4.00e-15
in energy, 2.78e-16 in kinetic energy, 1.05e-17 in pressure and exactly
zero in cell entries. Separate two-species angular-network controls check
fixed-duration NVE/extended-NPT energy refinement and exact continuation.
Type-3/type-9 angular formulas have errors at most 2.09e-17.

[results.json](results.json) records all controls; [angular-model.json](angular-model.json)
contains the complete native example weights. Tests independently check
Cartesian/cell gradients, rotations/translations/permutations, atomic
decomposition, normalization, invalid model rejection, minimization, and
protocol continuation after deleting the original weights and input.
[Equations, model format and scope](../../../docs/neural-networks.md).
