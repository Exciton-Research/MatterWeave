# Periodic dihedral tables

`TabulatedDihedrals` / `tabulated_dihedrals` reads source cyclic torsion
tables. Topology is `(i,j,k,l,type)` and coefficients are
`(type,knots,energies[,forces])`. Native angles and negative energy
derivatives use radians. Omitted or empty forces select source `NOF` mode.
Tables require at least three strictly increasing finite knots spanning
strictly less than two pi; overlapping periodic endpoint entries are
rejected. The first input angle may be negative or outside the usual range.

`interpolation` is `linear` or `spline` (default). `resolution` is the
uniform periodic runtime count, defaulting to the file count. Input and
runtime periodic splines use linear-time cyclic solves. Unlike bond/angle
tables, the source's preliminary interpolation follows the selected mode:
linear input interpolation for linear mode, cubic for spline mode.

## Conservative energy and cyclic work

With `NOF` and spline interpolation, force is the exact derivative of the
runtime periodic energy spline. Native energy and force follow that
source convention directly.

In other modes the source independently interpolates energy and force.
For `NOF` linear mode it first estimates nodal forces by centered energy
differences. Native preserves the resulting runtime force interpolation
and integrates it exactly, giving a quadratic or quartic piecewise energy
anchored at the source runtime energy at phi=0. Supplied energies remain
embedded for provenance and source comparisons. All derivatives, center
forces and cell work follow the same conservative native energy.

A periodic conservative force must have zero integrated work around a
cycle. Roundoff-sized mean force is removed. If the mean exceeds
`2e-12` of the maximum nodal force, loading fails by default. Setting
`project_mean=true` explicitly removes that mean torque. This changes the
supplied force law and is intended for users who choose that projection;
it is not applied silently. The option has no effect on `NOF` spline
energies, whose derivatives already have zero cycle work.

All three bond vectors use molecular minimum images. Analytic proper
torsion forces give full cell work. Active nonconstant tables require
defined bond planes. Constant force-integrated energies bypass unused
geometry. Periodic evaluation preserves the seam and arbitrary complete
angle shifts.

## Local files and source imports

The [runnable example](../examples/tabulated-dihedrals.json) imports
topology and source `Dihedral Coeffs # table` rows. Each source row is
`type filename keyword`. Both JSON forms also accept embedded arrays,
`files:[[type,"local.table","SECTION"]]`, or one `file` with
`sections:[[type,"SECTION"]]`. Python exposes `from_file`, `from_files`
and `read_dihedral_table(path,keyword)`.

Source table headers support `N`, `NOF`, `DEGREES`, `RADIANS`, `CHECKU`
and `CHECKF`. Degrees are the pinned source default. Degree forces are
converted to derivatives per radian. Source diagnostic filenames are
accepted as metadata; reading a native model does not write those files.
Entry indices, counts, units and wrapped ranges are validated. Quoted
source coefficient filenames can contain spaces. File paths resolve
relative to the JSON input and participate in output collision protection.

Checkpoints embed complete curves, topology and projection settings.
Protocols continue after all source files are removed. Point, sphere and
body NVE/NVT/NPT/Langevin dynamics support exact continuation. The separate
source `table/cut` bending envelope is provided separately by
[BendWeightedDihedrals](bend-weighted-dihedrals.md).

## Validation and references

The [benchmark](../benchmarks/dihedral_tables.py) and
[archived results](../benchmarks/results/dihedral-tables/README.md) retain
78 matched controls, 366 frames and 72 exact native continuations. Both
interpolation modes cover supplied forces and `NOF`, nonuniform input
knots, runtime counts 5/11, NVE/NVT/NPT, seam scans, radian/degree files,
reversal and winding. Forty-eight additional native finite-particle
ensembles include Langevin. All four modes have second order NVE drift.

One hundred thirty-six independent 75-digit cyclic spline and exact
cubic-force quadrature checks have maximum error `2.8e-16`. Source raw
energies are reconstructed separately within `3.5e-15`. Conservative
energy comparisons subtract the independently determined source/native
offset; raw source output and per-frame offsets are retained. Matched
forces and pressure are uncorrected, apart from native removal of
roundoff mean torques.

Twelve unchanged source decks audit energy/force interpolation. For
example, `NOF` linear force `-.22153279603` differs from raw source
negative energy derivative `-.33401122509`; native energy differentiation
agrees within `1.3e-12`. A separate constant-torque source table has cycle
work `1.25663706144`; native rejects it by default, while explicit mean
projection gives zero torque and constant energy. Parent sources are
unchanged.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_table.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/dihedral_table.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
