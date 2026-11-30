# Topology without bonded forces

ZeroBonds, ZeroAngles, ZeroDihedrals and ZeroImpropers retain typed molecular
topology while contributing exactly zero bonded energy, force and virial.
They support importing systems used for geometric analysis, configuring
nonbonded exclusions, or replacing selected force terms without deleting
the molecular connections.

```python
from matterweave import ZeroBonds, ZeroAngles

bonds = ZeroBonds(((0,1,1), (1,2,2)), ((1,1.1), (2,)))
angles = ZeroAngles(((0,1,2,1),), ((1,2.0943951023931953),))
```

Topology rows contain the ordered particle IDs followed by a positive type.
Bonds have two IDs, angles three, and dihedrals/impropers four. Each used type
requires a coefficient row. Unused coefficient types are retained. Distinct
IDs are required within each row, and duplicate rows or reverse duplicates
are rejected, matching native bonded topology conventions. IDs need not be
contiguous for scalar evaluation; native run files use zero-based rows.

ZeroBonds and ZeroAngles coefficient rows contain a type and optionally one
reference distance or angle. Omission means zero. Native angles use radians.
The equilibrium_distance(type) and equilibrium_angle(type) methods expose
these metadata. The values do not generate energy or force. ZeroDihedrals
and ZeroImpropers coefficient rows contain only the type.

No geometric differences, norms or angles are formed during evaluation.
Coincident coordinates and collinear angle/dihedral geometries therefore
remain valid for the zero interaction. Extreme finite coordinates whose
pair differences would overflow also contribute exact zeros. Unknown owner
IDs still fail. Other force models and analysis functions retain their own
geometry requirements.

## Input, coefficients and exclusions

```json
{"style": "zero_bonds", "bonds": [[0,1,1],[1,2,2]],
 "coefficients": [[1,1.1],[2]]}
```

The other styles are zero_angles, zero_dihedrals and zero_impropers with
fields angles, dihedrals and impropers respectively. They work with scalar
and NumPy dynamics, minimization, protocols and native checkpoints.

For a LAMMPS data-file system, topology='system' selects imported rows.
lammps_coefficients='zero' reads source zero-style coefficient sections:
only an optional reference for bonds/angles, and type-only rows for the other
two styles. Imported angle references convert from degrees to radians.
lammps_coefficients='zero/nocoeff' instead discards all fields after the
coefficient type, including nonnumeric text, matching the source nocoeff
option. It leaves reference values at zero. The importer accepts type-only
rows in these four primary bonded coefficient sections. Other coefficient
styles continue to enforce their own required values when converted.

```json
{"style": "zero_angles", "topology": "system",
 "lammps_coefficients": "zero/nocoeff"}
```

A top-level special_bonds specification includes zero_bonds in the connection
graph, just as for ordinary typed bonds. Zero bonded energies therefore do
not imply unmodified nonbonded interactions. For direct Python use, supply
the desired explicit SpecialBonds graph to each relevant pair potential.
An angle, dihedral or improper list alone does not create the bond graph.
Constraints remain explicit Rattle settings; reference metadata do not
silently enable constraints or infer their graph. Source fix shake can query
zero-style references, while native RATTLE uses its configured distances.

All topology, reference metadata and exclusions are embedded in native
checkpoints. Imported files can be deleted after constructing the run.
A coordinate trajectory alone does not reconstruct molecular topology.
See the [example](../examples/zero_bonded.json) and
[configuration runner](../examples/zero_bonded.py).

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):

| Interaction | Manual | Implementation |
| --- | --- | --- |
| Bonds | [bond_style zero](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_zero.rst) | [bond_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/bond_zero.cpp) |
| Angles | [angle_style zero](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_zero.rst) | [angle_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/angle_zero.cpp) |
| Dihedrals | [dihedral_style zero](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_zero.rst) | [dihedral_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dihedral_zero.cpp) |
| Impropers | [improper_style zero](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_zero.rst) | [improper_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/improper_zero.cpp) |

Native follows the zero energy/force/virial behavior, optional bond/angle
references, degree conversion and nocoeff semantics. Native enforces the
shared distinct-owner and duplicate-topology checks and stores settings in
its portable format rather than reading source binary restart files.

The [benchmark](../benchmarks/zero_bonded.py) compares eighty matched source
trajectories, crossing each style and their composition, two cells, two
timesteps, ordinary/nocoeff settings and free/Morse motion. Interacting cases
retain explicit 1-2/1-3 exclusions and half-weighted 1-4 pairs when bonds are
present. Eight separate 100-digit free-particle controls check the analytic
ballistic trajectory. Coincident and extreme finite geometries verify that
unused geometry is never evaluated. Two deleted-input import controls check
both coefficient modes and the retained exclusion graph. Raw source inputs,
dumps, outputs, portable checkpoints and measured differences are in
[the results](../benchmarks/results/zero-bonded/results.json).
