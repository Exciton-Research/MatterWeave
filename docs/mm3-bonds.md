# MM3 anharmonic bonds

`MM3Bonds` / `mm3_bonds` adds the source MM3 quartic bond law:

```text
d = r-r0
x = d/angstrom
U = K*d^2*(1-2.55*x+(7/12)*2.55^2*x^2)
F = -2*K*d*(1-(3/2)*2.55*x+(7/6)*2.55^2*x^2)
```

Coefficients are `(bond_type,K,r0)`, with no additional half factor.
`angstrom` is one Angstrom expressed in the native coordinate length unit,
not an energy or timestep conversion. It must be positive and finite and
defaults to one, matching source LJ/real/metal length conventions. Set
`1e-10` for SI meter coordinates, `1e-8` for CGS centimeters, or
`1.88972612` for the inspected source electron/Bohr convention. Native
uses dimensionless d/angstrom instead of first forming large dimensional
cubic/quartic coefficients. Both K and r0 may be signed, as in the source.
Zero K bypasses inactive polynomial powers.

Numeric scalar parameters are normalized before calculation and checkpoint
serialization, including NumPy scalar inputs.

Topology uses `(i,j,bond_type)` particle-ID rows in Python and zero-based
coordinate rows in run files. Pairs are undirected. Analytic radial forces
and molecular minimum-image displacements give full cell work. Negative
r0 retains its signed reference; it is not changed to its magnitude.
At coincident centers, zero K or r0 zero gives defined zero energy/force.
Other active radial cusps fail explicitly; the source instead returns
zero force at those undefined geometries.

The [runnable example](../examples/mm3-bonds.json) imports topology and
`Bond Coeffs # mm3` from its local data file. Source coefficients retain K
and r0 directly. Set `angstrom` explicitly when coordinate units require
it; units are not inferred from a data-file title. Both JSON potential
forms also accept embedded topology and coefficients. Automatic molecular
exclusions include the MM3 bond edges. Checkpoints embed all coefficients,
topology and length conversion; loaded protocols can continue after their
source files are deleted. Point/sphere/body NVE/NVT/NPT/Langevin dynamics
support exact continuation.

The [benchmark](../benchmarks/mm3_bonds.py) and
[archive](../benchmarks/results/mm3-bonds/README.md) retain 67 matched source
controls, 247 frames and 39 exact native continuations. They cover positive,
negative and zero strength, signed/zero reference, compression/stretching,
stationary length, periodic winding, three source ensembles, and static
LJ/real/metal/SI/CGS/electron unit controls. Only physical pressure units
are converted; no energy or force correction is applied. Numerical errors
are reported as force times angstrom and pressure times volume to compare
these widely different length scales.

There are 315 independent 100-digit dimensional quartic/derivative checks,
including length scales `1e-150` and `1e150`. Tests check Cartesian gradients,
all nine cell changes, imports, domain validation, arbitrary particle IDs,
automatic exclusions and deleted-source continuation. Twenty-four native
finite-particle/bath controls include Langevin. Two NVE refinement series
have energy-drift ratios approaching four. A separate source-overlap audit
retains its zero force and nonzero energy, while native rejects the
nonstationary cusp.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[`bond_mm3.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_mm3.rst),
[`bond_mm3.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/bond_mm3.cpp), and unit constants in
[`update.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/update.cpp). The corresponding OPENMP and KOKKOS
copies use the same quartic law and Angstrom conversion; source numerical
controls use the serial base style. This bond feature does not imply
complete MM3 nonbonded force-field assignment.
