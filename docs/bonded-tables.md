# Tabulated bonds and angles

`TabulatedBonds` / `tabulated_bonds` and `TabulatedAngles` /
`tabulated_angles` read source molecular force tables and integrate their
interpolated forces to obtain conservative energies. Both provide typed
topology, analytic Cartesian forces and full cell work.

Bond topology is `(i,j,type)`; angle topology is `(i,j,k,type)` with central
atom `j`. Explicit coefficients are:

```text
(type, knots, energies, forces [, endpoint_force_derivatives [, equilibrium]])
```

All arrays have equal length, with at least two finite values and strictly
increasing knots. Bond knots are nonnegative lengths. Native angular knots
are radians and must span exactly zero to pi. Forces are `-dU/dq`;
endpoint derivatives are `dF/dq`, not energy curvature. If omitted, they
are estimated from the first and last secants. Equilibrium metadata
defaults to pi for angles and the lowest supplied energy knot for bonds.
Constraints remain explicit native constraints.

## Interpolation and energy

`interpolation` is `linear` or `spline` (default). `resolution` is the
number of uniformly spaced runtime knots; it defaults to the input count.
A clamped cubic spline first resamples the input forces. Runtime linear
interpolation gives piecewise linear forces; spline interpolation gives
piecewise cubic forces. Their exact integrals give piecewise quadratic or
quartic energies, anchored at the first supplied energy. Compensated prefix
integrals reduce accumulated roundoff in long tables.

The source independently interpolates supplied energies and forces. Those
interpolants generally are not derivatives of one another. Native uses
the conservative force integral; the other supplied energies remain
embedded for provenance and source comparisons. This difference is present
even for an exact harmonic table with linear interpolation. The
[benchmark](../benchmarks/bonded_tables.py) independently reconstructs the
source energy and records its offset rather than altering source output.

Molecular distances and angular arms use their minimum images. Angular
geometry uses normalized cross products and `atan2`, without a sine floor.
Stationary collinear endpoints are supported; a nonzero endpoint angular
force is a Cartesian cusp and fails. Overlapping bonds require zero radial
force. Bond coordinates outside the closed table range fail explicitly.

## Local files and source import

The [bond example](../examples/tabulated-bonds.json) and
[angle example](../examples/tabulated-angles.json) import source data-file
topology and `table` coefficient rows. Both JSON forms also accept explicit
arrays, one file with selected sections, or multiple files:

```json
"tabulated_angles": {
  "angles": [[0, 1, 2, 1]],
  "files": [[1, "bending.table", "BEND"]],
  "interpolation": "spline",
  "resolution": 101
}
```

For a single file use `"file":"bending.table"` and
`"sections":[[1,"BEND"]]` instead of `files`. Paths are relative to the
JSON file, including table names imported from coefficient rows. Choose
file input or explicit coefficients. Source data rows are
`type filename keyword`; both `Bond Coeffs` and `Angle Coeffs` are supported.

`read_bonded_table(path, keyword, angle=False)` returns native knot, energy,
force, endpoint-derivative and equilibrium arrays. `from_file` and
`from_files` embed these in either model. Table sections support comments,
`N`, optional `FP` and optional `EQ`. Angle files use degrees, forces per
degree and force derivatives per degree squared; all three are converted
to radians. Section indices and entry counts are validated.

Loaded arrays and topology are embedded in protocols/checkpoints. Original
files may be deleted after loading. Imported table paths participate in
output collision protection. Bond topology supplies automatic molecular
pair exclusions. NVE/NVT/NPT/Langevin and point/sphere/body continuation are
supported.

## Validation and references

[Archived results](../benchmarks/results/bonded-tables/README.md) retain 70
matched controls and 358 source frames. Both interpolation modes use
nonuniform file knots, different runtime resolutions, explicit and default
endpoint derivatives, and wound molecular paths. Twenty-four additional
native ensembles include finite particles and Langevin. All 48 dynamic
controls continue exactly. Independent dense 70-digit spline solves and
exact cubic-force quadrature check 136 coordinates, including a quartic
analytic energy; maximum observed error is `8.9e-16`.

Six unchanged source decks demonstrate independently interpolated energy
and force. Three further decks reproduce the source angle sine floor:
source work `.00701429696` versus native/analytic `.70142969603` near
collinearity. Native work agrees with its finite energy difference within
`3.2e-10`. Native does not reproduce source extrapolation outside the
documented bond table range. No parent source is changed.

Both manuals and implementations were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[bond manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_table.rst),
[angle manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_table.rst),
[bond source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/bond_table.cpp),
and [angle source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/angle_table.cpp).
