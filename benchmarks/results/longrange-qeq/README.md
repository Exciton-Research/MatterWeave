# Native long-range charge equilibration

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.longrange_qeq --lmp /path/to/lmp --out /tmp/longrange-qeq
python3 -m unittest tests.test_longrange_qeq -v
```

[results.json](results.json) records 16 reference cases and 12 exact native
continuations. The source is unchanged serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE enabled. The reference
minimum is reconstructed independently from source electrostatic energy
Hessians and a dense constrained solve; generic short-range source QEq is
not treated as an Ewald-coupled solver.

Cases cover direct and mesh kernels, tilted periodic cells and open-z slabs,
neutral and net-charged groups, selected active particles, fixed outside
charges and molecular weights. Maximum charge difference from the source
energy minimum is 1.88e-10; maximum native stationarity residual is 4.45e-16.
At matched native charges, maximum raw energy difference is 1.22e-10 and
force difference 2.53e-10. Atomic chi*q+eta*q*q/2 is explicitly added to
source energy. No fitted constants are used.

Raw pressure differences reach 6.80e-6 because standard source Ewald omits
background and slab cell-work terms that native retains as energy
derivatives. Source real erfc and Gaussian-prefactor approximations also
remain visible in raw fields. These values concern the recorded reduced-unit
inputs and explicit convergence controls, not universal parameter accuracy.

The independent two-site CsCl charge minimum uses the analytic Madelung
energy: `q=1/(22-2*M/sqrt(3))`. The recorded charge error is zero at the
displayed double precision with complete real images, cutoff 4.53, alpha
1.3 and reciprocal kmax 8. Halving dt from .002 to .001 over equal duration
reduces physical/extended-energy drift by approximately four in all 12
NVE/NVT/xy-pressure cases; tiny NVE drifts approach rounding precision.

Tests additionally check relaxed position/cell derivatives, charge-response
symmetry and energy gradients, mesh convergence, strict group totals,
unstable zero-residual stationary points, nonconvergence, embedded coefficient
files, inherited exclusions and exact continuation after removing inputs.
[Equations and scope](../../../docs/longrange-qeq.md).
