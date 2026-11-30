# PDB coordinate export

PDBWriter and write_pdb write fixed-column coordinate ensembles with the
standard library. They accept State, NumPy Frame and imported LammpsData
snapshots. The command line supports --dump-format pdb and optional
--dump-elements C H for types 1, 2, ...:

```python
from matterweave import PDBWriter

with PDBWriter('trajectory.pdb', type_elements={1: 'C', 2: 'H'}) as writer:
    for frame in frames:
        writer.write(frame)
```

See the [input](../examples/pdb_export.json) and
[runner](../examples/pdb_export.py). For command-line use:

```sh
PYTHONPATH=. python3 -m matterweave --input examples/pdb_export.json \
  --backend numpy --dump trajectory.pdb --dump-format pdb --dump-elements C H
```

## Represented fields and precision

Every snapshot becomes a sequential MODEL/ENDMDL pair, including a single
snapshot. An uninterpreted REMARK 250 records its native step; duplicate
steps at protocol boundaries remain separate models. The reader selects
one-based model ordinals and starts its step at zero. Final close writes
connectivity and END. There can be at most 9999 models and 99999 owners.

Unwrapped Cartesian centers use the PDB 8.3 fields: three decimal places.
Values are rounded before checking their field width. Rounded coordinates
must fit -999.999 through 9999.999. Overflow is rejected, without wrapping,
clipping or a nonstandard serial encoding. No length-unit conversion is
inferred; PDB consumers conventionally interpret coordinates as Angstroms.

Owners are sorted by their integer IDs. By default they receive sequential
positive serials. preserve_ids=True keeps IDs from 1 through 99999.
type_elements explicitly maps types to one/two-letter element symbols;
otherwise imported CoordinateData elements are retained when available,
or anonymous X is written. No chemistry is inferred from types or masses.
All exported owners use HETATM, suitable for generic simulation particles.
This writer does not construct a protein sequence or deposition entry.

The file contains no velocities, masses, pressure, energy, radii, body
orientation, intrinsic spin, charge velocity or restart phase. Native
partial charges are omitted. formal_charges=True explicitly requests PDB
formal-charge fields and requires integer charges from -9 through 9.
Partial charges cannot be rounded into chemical formal charges. Omitted
charges and velocities start at zero on import; masses must be supplied.
Use [extended XYZ](extxyz-export.md) for additional physical snapshot
fields and complete checkpoints for exact ensemble continuation.

## Cell, residues and connectivity

A fixed cell is written once as CRYST1 lengths (9.3) and angles (7.2),
with P 1 symmetry. Cell-angle contractions use normalized directions;
rounded lengths/angles must still define a valid positive cell. This
record retains limited precision and does not encode native periodic
flags. Import defaults to open boundaries; supply periodic explicitly
when needed. Cell origins remain native zero. No cell is invented when
State.cell is absent. Models must have exactly the same cell, including
its boundary mask. For changing-cell runs, write separate snapshot files
or use an appropriate trajectory format.

residues supplies one (chain, number, insertion, residue_name, atom_name)
row in original owner order. Imported residue metadata are retained when
available; defaults are blank chain/insertion, residue number 1, UNK and
the element as atom name. Fields are checked before writing: one-character
chain/insertion, four-column integer residue number, three-character
residue name and four-character atom name. Single-letter element atom
names use the standard leading space unless the name starts with a digit
or fills all four columns. Occupancy is 1 and temperature factor is 0;
neither is inferred from dynamics.

bonds supplies owner-ID pairs. When omitted, an imported data snapshot's
Bonds section supplies explicit connectivity. CONECT is redundant in both
directions, sorted by serial and split into groups of four neighbors.
Repeated/reversed pairs are deduplicated. Bond orders, interaction types,
angles and higher topology are not represented. Missing owners and self
bonds are rejected; there is no distance-based bond inference.

## Output safety and limits

A model is fully checked before its first output byte. The first valid
model opens a new file exclusively; an invalid first model creates no
file. Later invalid models preserve the completed prefix. Closing after
an error finishes that prefix with its connectivity and END. close is
idempotent and later writes fail. An empty ensemble fails without creating
a file. Existing files are never overwritten.

Models require the same owners, types, labels, residues, represented formal
charges, bonds and cell. Coordinate order may change when IDs are present;
metadata follow owners. max_atoms defaults to 99999 and cannot exceed the
PDB serial limit. max_bytes defaults to 16 MiB for a formatted model and
its connectivity; explicit bond lists are bounded to four times max_atoms.
These checks avoid producing malformed fixed-width records.

## References and validation

The format follows the primary wwPDB 3.3
[coordinate records](https://www.wwpdb.org/documentation/file-format-content/format33/sect9.html),
[CRYST1 records](https://www.wwpdb.org/documentation/file-format-content/format33/sect8.html)
and [connectivity records](https://www.wwpdb.org/documentation/file-format-content/format33/sect10.html).
LAMMPS revision 06428256f980b63d014d81b9ad973a6141976a1b supplies the
[molfile manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_molfile.rst),
[interface implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLFILE/dump_molfile.cpp),
[converter](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/python/dump2pdb.py) and
[converter implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/python/pizza/pdbfile.py).
The molfile path requires an external VMD plugin and is not counted as a
native PDB-output comparison. Its interface also converts coordinates to
single precision. The unchanged Python converter is run directly with
an explicit ATOM template; its fixed-width coordinates and metadata are
compared to native HETATM fields after the six-character record name.

The [benchmark and raw evidence](../benchmarks/results/pdb-export/README.md)
include matched source trajectories, independently computed 100-digit
coordinate rounding, explicit charge/identity/connectivity checks and all
native particle shapes and ensembles. Pressure runs use one file per
snapshot. Exact physical checkpoint continuation is checked separately
from the fresh point-particle systems created by coordinate import.
