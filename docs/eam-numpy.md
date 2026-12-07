# NumPy EAM and conserved-momentum temperature controls

The optional EAM array path evaluates the same DYNAMO tables as the scalar
implementation, with per-run Verlet candidates and array interpolation.
Select `array_backend="numpy"` on an EAM object used by `periodic_md`.
The default remains `"reference"`; ordinary `evaluate(State, ...)` always
uses the independent scalar implementation. NumPy is required only when
the array path is used.

```python
from dataclasses import replace
from matterweave import EAM

model = replace(EAM.from_funcfl("Cu_u3.eam", element="Cu"),
                array_backend="numpy", skin=0.3)
```

The same fields are accepted in a native JSON potential descriptor:

```json
{"style": "eam", "file": "Cu_u3.eam", "format": "funcfl", "element": "Cu",
 "array_backend": "numpy", "skin": 0.3}
```

This path currently requires one independent native EAM term in point-particle
array dynamics. It supports funcfl, alloy and Finnis-Sinclair density tables,
explicit NULL element mappings, and orthogonal or tilted periodic cells.
Each periodic cutoff must fit within half the corresponding cell face
height. This restriction makes component wrapping sufficient for finding
images inside the cutoff; it does not replace the general closest-vector
operation elsewhere in the engine.

Candidates are rebuilt after sufficient particle displacement or cell
contraction. Changing tilts rebuilds the list. Pair ordering remains stable
when a checkpoint rebuilds its candidates. Checkpoints retain the selected
backend, skin, table values, thermostat settings and chain phase. Exact
continuation is checked within a given backend and numerical environment;
different backends need not have identical rounding or long trajectories.

## Run a complete copper example

With the arrays extra installed and a local copy of the recorded LAMMPS
`Cu_u3.eam` tabulation, run from the package checkout:

```sh
python examples/copper_thermal.py /path/to/lammps/potentials/Cu_u3.eam \
  --out build/copper-usage
python -m matterweave --resume build/copper-usage/checkpoint.npz \
  --steps 20 --pressure --temperature
```

The example saves temperature in kelvin and pressure in GPa. The generic
resume CLI uses the checkpoint's internal units: its temperature is `kB*T`
in eV and its pressure is in eV/angstrom^3. Convert with
`T_K = T_cli / 8.617343e-5` and `P_GPa = P_cli * 160.2176634` when comparing
that output with the example's saved CSV. Unit labels do not convert values.

The script checks the potential digest, builds a 108-atom FCC cell, projects
the initial center velocity and selects the NumPy EAM path with `extra_dof=3`.
It writes full scalar records, a coordinate trajectory, a final checkpoint
and units/thermal metadata. In the desktop, choose **Open saved result** and
select `build/copper-usage` to inspect temperatures, momentum and coordinates.
Output directories must be new; existing results are not overwritten.

The default 1000 steps span only 2 ps. This is a usage example with startup
behavior retained, not a converged expansion or stiffness calculation.
The [copper confirmation protocol](copper-confirmation.md) uses longer
prescribed windows and independent parents for those measurements. The
potential file is supplied separately; it is not downloaded by the script.

## Conserved center momentum

`NoseHoover`, `IsotropicNPT` and its cell-control variants accept an explicit
`extra_dof` count. It is subtracted from the particle thermostat's thermal
degrees of freedom, in addition to any RATTLE constraints. Piston masses
and MTK denominators retain their source atom-count conventions. The
default count is zero, preserving the existing all-3N point-particle behavior.

For monatomic simulations initialized with zero total momentum, use
`extra_dof=3` consistently with that conserved constraint. Remove the initial
mass-weighted center velocity before integration. For equal-mass copper,
this is `velocities -= velocities.mean(axis=0)`. An initial projected
Gaussian sample has the corresponding Maxwell distribution; no subsequent
speed rescaling is required.

```python
from matterweave import IsotropicNPT, Langevin, NoseHoover

kb = 8.617343e-5  # eV/K, matching the recorded LAMMPS metal conversion
npt = IsotropicNPT(300*kb, 0., .1, 1., tchain=3, pchain=3, extra_dof=3)
nvt = NoseHoover(300*kb, .1, tchain=3, extra_dof=3)
bath = Langevin(300*kb, .1, 294701, zero=True, extra_dof=3)
```

The Langevin count changes temperature reporting; its physical noise
amplitude still follows the prescribed bath temperature. `zero=True`
subtracts the mean random force so initially zero momentum is preserved.
The controls above are alternative ensembles. The count alone does not
project velocity, constrain momentum, or certify equilibration. With a
nonzero count, scalar Langevin reporting uses the declared exclusions plus
explicit RATTLE bonds, including when continuing a previously yielded State.

Frames report all declared exclusions through `removed_dof`, and checkpoints
preserve their control settings. Sphere and ellipsoid temperature accounting
also retains the declared exclusions alongside rotational degrees of freedom.

## Validation and source conventions

Analytic embedding forces, independent scalar energies and virials, alloy
and NULL mappings, cutoff boundaries, cell changes and exact checkpoint
continuation have dedicated tests. Deterministic copper controls compare
zero-momentum NPT and tilted NVT against LAMMPS at 108, 256 and 864 atoms,
at both 300 and 600 K, using 80 steps and a preset maximum absolute error
of 1e-8. These implementation controls do not establish production ensemble
convergence or material accuracy.

Numerical references are the parent source's `src/MANYBODY/pair_eam.cpp`,
`src/fix_nh.cpp`, `src/compute_temp.cpp` and `src/compute_temp_com.cpp`, with
the [EAM](https://docs.lammps.org/pair_eam.html),
[Nose-Hoover](https://docs.lammps.org/fix_nh.html),
[temperature degrees of freedom](https://docs.lammps.org/compute_modify.html)
and [Langevin](https://docs.lammps.org/fix_langevin.html) manuals.
