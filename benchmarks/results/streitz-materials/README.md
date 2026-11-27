# Native Slater and Streitz-Mintmire validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.streitz_materials --lmp /path/to/lmp \
  --lammps /path/to/lammps --out /tmp/streitz-materials
python3 -m unittest tests.test_streitz -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with QEQ, KSPACE and MANYBODY.
[results.json](results.json) records input hashes and every comparison.
No reference patch or LAMMPS runtime dependency is used for this milestone.

Nine direct `qeq/slater` checks cover Al/O cut, Wolf and DSF kernels,
zero/2/7 Angstrom taper widths where the source supports them, and Ga/N
parameters. A 7 Angstrom taper is active across the small test cluster.
Native Slater charges agree within `6.00e-15` elementary charge.

Ten Streitz comparisons cover Wolf/DSF energies with those three taper
widths, NVE/NVT/triclinic NPT with the supplied Al/O EAM model, and the
**full 2,160-atom imported alumina system**. All three seven-frame
trajectories restart exactly. The full alumina case uses the supplied
cell and a 12 Angstrom cutoff; it is a static comparison with variational
charges and EAM, rather than a small extracted cluster or long trajectory.

| Observable | Maximum absolute error |
| --- | ---: |
| Streitz charge versus minimum reconstructed from reference energies | 2.11e-15 elementary charge |
| Full Streitz plus EAM energy | 8.48e-10 eV |
| Corrected reference Cartesian force | 8.65e-14 eV/Angstrom |
| Corrected reference configurational pressure | 1.20e-13 eV/Angstrom^3 |
| Slater force versus five-point energy derivative | 1.48e-10 eV/Angstrom |
| Streitz force versus five-point energy derivative | 1.19e-10 eV/Angstrom |

The native full alumina initialization through the dynamics entry point
takes 30.90 s with Python 3.14.4 and NumPy 2.5.5. This includes charge
solving and repeated force evaluation. The small seven-frame EAM/charge
trajectories take about 0.003 s. These are single-process Python reference
kernels. Short checks establish numerical implementation on the stated
inputs, not long-term material stability or the physical accuracy of an
arbitrary fit.

## Charge and force conventions

`StreitzMintmire` minimizes the actual reported `coul/streitz` pair energy.
The reference `qeq/slater` fix uses different cutoff corrections. To
validate the native minimum independently, the benchmark evaluates the
unmodified reference pair energy at positive/negative basis charges and
pair sums, reconstructs its complete quadratic Hessian and linear term,
and solves the neutral constrained system. Six Wolf/DSF/taper cases
agree to the precision shown above. The native `SlaterQEq` class instead
retains the charge-fix kernel and is compared directly to that fix.
The two classes are not interchangeable cutoff conventions.

Reference `wolf_sum` and `fennell_sum` also subtract `dwoself=p'(rc)`
from the point-Coulomb force derivative beyond the derivative of their
reported energy, where `p=erfc(alpha*r)/r`. The extra source pair force
is `coupling*q_i*q_j*p'(rc)*delta/r`. The benchmark records raw force
and pressure differences, then subtracts this specific term and its
work tensor for the conservative comparison. Raw differences reach
`9.92e-4` eV/Angstrom on the small cases and `2.20e-5`
eV/Angstrom^3 in full-system pressure. They are not hidden in an error
tolerance. Native forces are independently checked against their own
reported energy derivatives. No matching source trajectory is claimed.

## Independent and integration checks

Fourier-space quadrature of the two normalized Slater densities checks
24 integral values, with equal and unequal exponents, differences of
`1e-12`, zero separation and separations down to `1e-8` Angstrom.
Independent equal-exponent dimer formulas check the complete charge
minimum and energy for both classes and all supported kernels.
Small-separation series and adaptive-precision evaluation preserve the
equal-exponent limit without the divergent cancellation of direct formulas.

Unit tests additionally check all Cartesian and six strain derivatives
with active tapers and nonzero total charge, fixed external charges,
minimization, energy scaling, parameter errors, convergence failures,
scalar/array agreement and exact restart in all six native ensembles.
Protocols continue after deleting their parameter and run files.
[Equations, units and model scope](../../../docs/streitz.md).

All 406 source and installed-wheel tests pass. The standard-library suite
passes with 180 array-dependent skips; eleven older checkpoint formats
continue exactly. Parent source checks pass; the documentation check
cannot complete because Doxygen is absent in this environment.
