# Native CTIP and NiO EAM/FS validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.ctip_materials --lmp /path/to/lmp \
  --lammps /path/to/lammps --out /tmp/ctip-materials
python3 -m unittest tests.test_ctip tests.test_eam -v
python3 -m benchmarks.dynamo_reader_audit --potentials /path/to/lammps/potentials \
  --out /tmp/dynamo-reader-audit.json
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with EXTRA-PAIR, QEQ and
MANYBODY. No source patch or LAMMPS runtime dependency is required.
[results.json](results.json) records twelve cases, input hashes,
per-case errors and four exact checkpoint continuations.

Fixed-charge cases exercise values inside, outside and exactly on the
Ni/O penalty bounds. Four damping cases include zero damping. Short
NVE/NVT/triclinic NPT trajectories use the supplied Ni/O EAM/FS fit.
A declared synthetic narrow-bound case tests evolving active penalties;
it is not a material parameterization. A separate static comparison
uses **all 1,728 atoms** of the supplied NiO crystal, its original cell,
12 Angstrom cutoff, variable charges and EAM/FS.

| Check | Maximum absolute error |
| --- | ---: |
| Charge versus minimum reconstructed from reference pair energies | 7.21e-14 elementary charge |
| Corrected reference energy, including full NiO | 3.06e-9 eV |
| Corrected reference Cartesian force | 6.93e-14 eV/Angstrom |
| Corrected reference configurational pressure | 1.25e-12 eV/Angstrom^3 |
| Force versus five-point energy derivative (small cases) | 1.50e-9 eV/Angstrom |

The full NiO initialization through the native dynamics entry point takes
12.70 s with Python 3.14.4 and NumPy 2.5.5, including charge solving and
repeated force evaluation. The small seven-frame EAM/FS trajectories take
about 0.003-0.004 s. These are single-process reference-kernel measurements,
not material-stability or force-field-accuracy claims.

## Reference numerical conventions

Native energy and forces use standard-library erf/erfc. The source uses
its five-coefficient erfc approximation in energy, and substitutes that
approximation into analytic exact-erfc derivative formulas for force and
cutoff shifts. The benchmark records raw differences and separately
calculates the resulting energy, force and work offsets, without patching
the reference. Raw differences reach `0.01176` eV in the full crystal,
`3.21e-6` eV/Angstrom in the outside-bound fixed-charge case, and
`2.60e-7` eV/Angstrom^3 in crystal pressure. The corrected values in the
table are not described as raw reference agreement.

Specifically, with `d(r)=erfc_approx(alpha*r)-erfc(alpha*r)` and `c=rc`,
the source-minus-native pair-kernel energy offset divided by coupling is
`d(r)/r-d(c)/c+(r-c)*d(c)/c^2-(r-c)^2*d(c)/c^3`. Its source force-formula
derivative offset is `-d(r)/r^2+d(c)/c^2-2*(r-c)*d(c)/c^3`. The self-energy
offset is `-1.5*coupling*d(c)*sum(q_i^2)/c`. These known formulas account
for the raw differences; finite energy derivatives independently validate
the native conservative force.

The source `qeq/ctip` fix also divides cutoff erfc by cutoff before
assembling shifts that divide it again, unlike `pair coul/ctip`.
Native charges minimize the reported pair energy. The results preserve
raw charge-fix differences: `0.05959` elementary charge at damping `.1`
and `0.0001185` at `.3` on the four-site cluster. Native response lowers
the corresponding energy by `0.03142` and `1.44e-7` eV. The native minimum
is independently recovered by reconstructing the quadratic energy from
reference pair evaluations inside the unpenalized intervals, with the
known erfc offsets removed. Thus the charge validation does not assume
the source fix minimizes its pair energy.

## Charge bounds, input repair and integration checks

An independent analytic dimer tests an outside-bound minimum from four
initial charge guesses. An exhaustive solve over all 81 penalty-branch
assignments checks the general four-type nonlinear minimum. Tests cover
all Cartesian and six strain derivatives, smooth cutoff limits, selected
charges with fixed external charges, nonzero total charge, scaling,
minimization, unstable zero-residual states, inner and outer convergence
failures, scalar/array agreement and exact restart in all six native
ensembles. Protocols continue after deleting parameter files.

The real NiO benchmark exposed a preexisting DYNAMO reader defect:
its oxygen metadata has three fields, while the old token reader always
consumed four and stole the first embedding sample. Readers now consume
metadata as a line and require only atomic number/mass. Lattice fields
are optional in setfl, FS, funcfl and ADP. Tests check two-, three-, four-
and extra-field records with comments, comparing complete tables and
force evaluations against independently constructed objects.
[dynamo-reader-audit.json](dynamo-reader-audit.json) inventories all
32 supplied DYNAMO files. All 32 now load, and all 31 previously readable
embedded coefficient specifications retain exactly the same hashes.
The previous inventory used the installed `f5cf26f` package; the audit
script above reproduces the current inventory.

All 414 source and installed-wheel tests pass. The standard-library suite
passes with 183 array-dependent skips, and all eleven older checkpoint
formats continue exactly. Parent source checks pass; documentation checks
cannot complete without Doxygen.
[Equations, solver, units and scope](../../../docs/ctip.md).
