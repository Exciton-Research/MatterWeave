# Third-generation COMB

`COMB3` / `comb3` implements the complete `polar_off` COMB3 energy:
charge-dependent repulsion, three exponential attractions, bond order,
coordination-dependent angular functions, coordination/radical/torsion
libraries, polynomial angular corrections, switched dispersion, atomic
charge polynomials and barriers, Slater electrostatics and charge-field
terms. Cartesian forces, charge gradients and cell work differentiate
the same complete energy.

```python
from matterweave import COMB3, evaluate

model = COMB3.from_file("ffield.comb3",
    type_elements=((1,"C"),(2,"H")), library_file="lib.comb3")
result = evaluate(state, [model], virial=True)
```

```json
{"style":"comb3", "file":"ffield.comb3", "library_file":"lib.comb3",
 "type_elements":[[1,"C"],[2,"H"]], "coulomb_mode":"force_shift"}
```

Paths are relative to the run file. If required library terms are active,
an omitted `library_file` uses `lib.comb3` beside the coefficient file.
Inline `records` contain three element names followed by 71 coefficients
in source order. Inline `library` contains the expanded numerical library
records. Comments, wrapped parameter records and Fortran D exponents are
accepted. The [example](../examples/comb3.json) uses unchanged archived
parameters and the C/O/H library.

Types map to case-sensitive elements; aliases and explicit `null`/`"NULL"`
exclusions are supported. Excluded sites contribute no environment, charge
energy or force and may overlap. Unknown types are errors. Every ordered
triplet of mapped elements needs one record. The distributed file contains
512 records for eight elements, including mixtures at different fitting
stages; choose the material according to the status table in the source
manual. Loading a parameter record does not establish its predictive accuracy.

## Complete response and units

By default charges minimize the complete energy with selected sum
`total_charge=0`. `particles` selects variable particle IDs; all other
included charges stay fixed and continue to contribute to the energy.
The deterministic nonlinear solver starts selected charges uniformly,
checks the actual charge-gradient residual and checks positive curvature
on the constrained subspace. Defaults are `tolerance=1e-10` and
`max_iterations=500`. `equilibrate_charges=false` retains supplied charges.
Soft atomic bounds add `100*(q-qmin)^4` below qmin and the corresponding
qmax term above qmax, alongside the fitted fourth-degree self polynomial.
The source COMB3 atomic energy has no added Wolf charge-square self term.

Published parameters use eV, Angstrom and elementary charge. Defaults
`coupling=14.399645`, `alpha=0.2` retain those units. `energy_scale`
multiplies energy, force and work after response; `field` adds the explicit
energy `-sum(q_i*field dot position_i)`. Masses remain user inputs:
source metal masses in Da multiply by `1.0364269e-4` for native inertial
units with ps time, and source bar divides by `1.6021765e6` for eV/A^3.

Charge-dependent amplitudes use cancellation-resistant changes from their
neutral values during minimization. This resolves small energy changes
when chemical potentials have nearly converged, while retaining the
requested residual tolerance. Stable Slater/core combinations evaluate
their finite short-distance limits directly, avoiding cancellation of
opposing inverse-radius terms. Active exact overlaps remain undefined.

The same complete energy supports [finite-mass charge propagation](charge-dynamics.md),
[scheduled charge updates](charge-schedule.md), and explicitly supplied
[joint induced-dipole response](reactive-polarization.md). The latter is
a separate combined functional with caller-supplied polarization parameters.
The pinned COMB3 manual specifies `polar_off` for its supported source
model; this native class implements that functional.

## Library and conservative conventions

The reader retains the full pinned library: four coordination, three
radical and one torsion spline families, 4/4/11 grid bounds, angular
samples and all global-coordinate cubic coefficients. It validates
dimensions, indices, completeness and finite values. A referenced library
family must be supplied. Both coefficient and library files are included
in run-file dependency protection, including dictionary potential syntax.
Checkpoints embed every table and setting and reopen neither file.

The source Coulomb energy uses an energy shift, while its radial force
also subtracts a point-kernel force shift. Native `energy_shift` (default)
differentiates the written energy. `force_shift` adds the corresponding
pair energy `coupling*q_i*q_j*point_force*(r^2-rc^2)/2`, making the shifted
force conservative as well. Both modes use analytic Slater and core
functions in place of independent source energy/force lookup tables.
The largest active Coulomb radius supplies their common edge constants.
Each record retains its own finite pair and charge-field cutoff.

Library cubics are differentiated as written, including zero-coordinate
limits. Their actual clamping is included in derivatives. Angular lookup
energies use their actual linear slope; source interpolated derivative
tables and near-integer snapping can differ. Directed endpoint terms are
averaged symmetrically, so atom IDs do not choose different physical pair
energies. Source torsion gates requiring both arm sines greater than 0.1
are retained, including their branch boundaries. Angular lookup knots and
these gates retain the corresponding piecewise model behavior.

Coordination-dependent core charges differentiate through all contributing
neighbors and pair energies. The source applies only part of that chain
rule. A titanium/oxygen audit has a raw source force difference of
`0.195632`; corrected source-energy derivatives agree with native forces
within `5.1e-10`. That discrepancy is retained, rather than changing the
native force away from its energy derivative.

Point/sphere/body integration, minimization, nuclear thermal and pressure
controls, protocols and exact continuation use the regular native
interfaces. Nearest-image cutoff restrictions apply; COMB3 image graphs,
molecular pair exclusions and distributed/accelerated kernels are separate
coverage items.

## Reproducible validation

The [benchmark](../benchmarks/results/comb3/README.md) retains 27 published
fixed-charge controls, 384 independent source-energy derivative probes,
eight source-energy charge searches with 544 samples, and nine matched
NVE/NVT/NPT nuclear trajectories containing 81 frames. Source inputs use
unchanged, hashed parameter and library files. Analytic kernel/table and
force-shift differences are accounted explicitly, with raw comparisons
preserved. Maximum corrected energy difference is `8.55e-9`; native and
corrected-source finite-difference checks differ from analytic derivatives
by at most `7.50e-7` and `5.90e-7` at the recorded probe spacing. The
piecewise angular lookup bounds this finite-step comparison near knots.

Independent source-energy minima match charges within `1.68e-8` and energy
within `7.55e-14`. Nine nuclear trajectory comparisons give maximum force
and pressure differences `7.17e-8` and `1.59e-12`. Four adiabatic energy
refinements approach a factor of four; 57 archived ordinary and finite-body
continuations are exact. Four isolated torsion energies and rotation forces
agree with a closed form within `7e-18`. Unit tests add an analytic nonlinear
atomic minimum, soft barriers, finite Slater limits, library polynomial
partials, fixed/relaxed gradients and all nine affine derivatives, aliases,
exclusions, 48 exact ensemble/composite-response continuations and a protocol
resumed after deleting its coefficient and library files.

Both manual and implementation were checked at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[COMB/COMB3 manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_comb.rst),
[COMB3 source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_comb3.cpp),
[parameter declarations](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_comb3.h),
[charge-fix source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/fix_qeq_comb.cpp),
[parameter file](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/potentials/ffield.comb3), and
[C/O/H library](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/potentials/lib.comb3).
