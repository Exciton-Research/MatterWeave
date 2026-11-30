# Bend-weighted periodic torsion tables

`BendWeightedDihedrals` / `bend_weighted_dihedrals` adds the source
`dihedral_style table/cut` angle/angle/torsion envelope to native periodic
tables:

```text
U = g(theta1)*g(theta2)*T(phi)
g(theta) = K,                                     theta <= lower
           K*(1-((theta-lower)/(upper-lower))^2), otherwise
```

Theta1 and theta2 are i-j-k and j-k-l. The scalar envelope K applies to
each angle, giving a total K squared factor below both onsets. Its sign
therefore does not change the interaction. As in the inspected source,
the quadratic continues beyond its zero at `upper`; it is not clipped
there. One angle above that root can give a negative energy. This behavior
is retained explicitly rather than inferred from the style name.

Topology, table coefficients, interpolation, resolution and mean projection
follow [TabulatedDihedrals](dihedral-tables.md). An additional `envelopes`
array contains `(type,K,lower,upper)` in native radians. Every table type
needs exactly one envelope. Signed finite parameters are accepted; the
reference angles must have a finite nonzero separation.

Analytic forces include the torsional derivative and both bending
derivatives of the same native energy. Full cell work uses all three
molecular minimum-image bonds. Isotropic trace is zero. Inactive scales,
zero table energies and simultaneous zero envelopes bypass unused
torsion geometry. Active undefined planes and nonstationary collinear
angular cusps fail explicitly.

## Inputs and continuation

The [runnable example](../examples/bend-weighted-dihedrals.json) imports
source topology, envelopes and a local periodic table. Source coefficient
rows are `type aat K lower_degrees upper_degrees filename keyword`.
Native converts both references and loads each named table section.

Both JSON forms can instead provide explicit `coefficients` and
`envelopes`, `files:[[type,"torsion.table","SECTION"]]`, or a single
`file` with selected `sections`. Paths resolve relative to the JSON file
and participate in output collision protection. Checkpoints embed curves,
envelopes and topology; source files may be deleted after loading.
Point/sphere/body NVE/NVT/NPT/Langevin dynamics support exact continuation.

## Conservative coupling and validation

With source `NOF` spline input, T(phi) is the source's conservative energy
spline, and native energy/force/pressure match directly. Other source
table modes interpolate torsional force independently from energy. Native
uses the conservative force-integrated T(phi) for both bending forces and
energy, so the complete coupled interaction remains conservative. Its
torsional force agrees with the source up to roundoff mean removal; its
bending forces can differ because the source uses its raw energy table.
These differences are retained as separate source audits.

The [benchmark](../benchmarks/bend_weighted_dihedrals.py) and
[archived results](../benchmarks/results/bend-weighted-dihedrals/README.md)
retain 64 matched `NOF` spline controls and 280 source frames. Profiles
cover positive/negative envelope scales, shifted onsets, runtime counts
5/11, NVE/NVT/NPT, one/both transition angles, roots, continuation beyond
the roots, reversal and winding. Matched cases apply no force, energy or
pressure correction.

Forty-eight additional native ensembles cover both interpolation modes,
supplied forces/`NOF`, finite particles and Langevin. All 66 dynamic
controls continue exactly; all four modes have second order NVE drift.
Eighty-four independent cyclic-energy and three-component angular-work
checks have maximum error below `8.9e-16`. Tests verify every Cartesian
and affine derivative, signed-scale symmetry, inactive/cusp limits,
coefficient conversion and deleted-input protocols.

Four unchanged source controls independently verify source/native coupling
in every table mode. For linear `NOF`, raw source energy is
`.04764961213` versus native `.03298443844`; the second-bend work is
`.13614174896` versus `.09424125268`. Each agrees with its independently
specified energy convention. `NOF` spline agrees directly within
`8.4e-17`. No parent source is changed.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_table.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/dihedral_table_cut.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
