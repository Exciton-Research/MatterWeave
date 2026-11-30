# PDB and XYZ coordinate import

Use `read_pdb`/`read_xyz` in Python or `format:"pdb"`/`format:"xyz"` in a
run-file `system` block. Both readers use the standard library and require
explicit `mass_by_element` rows. No force field, chemical bonds, missing
atoms, partial charges, mass units or coordinate units are inferred.

```json
"system":{"file":"molecule.pdb", "format":"pdb",
          "mass_by_element":[["C",12.011],["H",1.008]],
          "type_by_element":[["C",1],["H",2]], "model":1, "altloc":"A"}
```

Explicit `type_by_element` rows assign distinct positive integer types.
Otherwise types follow sorted selected symbols. Invalid, missing or duplicate
mappings are rejected. Symbols are normalized as chemical symbols; atom
names are not used to guess elements. `CoordinateData` exposes `state`,
`elements`, `comment`, `residues`, `topology`, `rows(...)` and `run_fields()`.

## XYZ

A positive atom count and required comment precede exactly that many
`element x y z` rows. Coordinates must be finite. Multiple frames use
zero-based `frame` selection. Comments are retained but extended-XYZ
property/lattice declarations are not interpreted; extra atom columns and
numeric atomic-number variants are rejected. Charges/velocities start at
zero and no cell or topology is inferred. Python can supply a Cell; run
files can supply top-level cell, charge, velocity and interaction fields.
Use the separate [extended XYZ reader](extxyz-import.md) for declared column
types, cell periodicity, velocities, masses and retained reference metadata.

## PDB

Fixed-column ATOM/HETATM supplies serials, Cartesian coordinates, elements
and optional formal charges such as `1+`. Selected atoms are sorted by
original serial; run files renumber this order to zero-based rows. Residue
metadata retain chain, residue number, insertion code, residue and atom
names. Formal charges are not force-field partial charges; explicit charges
may override them.

`model` selects a one-based MODEL ordinal, independent of its printed
serial. Blank alternate sites and the chosen `altloc` are retained; default
label A. Sites are not averaged and missing A sites are not silently replaced
by B. Malformed models, duplicate selected serials and missing elements fail.

CRYST1 lengths/angles define a restricted triclinic Cell. Directions default
to open: a unitary CRYST1 placeholder is not assumed to be a periodic MD
box. `periodic` inside `system` explicitly enables CRYST1 directions;
top-level cell fields override imported fields. Complete canonical zero-offset
SCALE matrices are checked against CRYST1. Noncanonical transforms require
explicit conversion. ORIGX/assembly transforms are not applied; coordinates
are used as written without biological/crystallographic assembly expansion.

Distinct CONECT pairs become type-one bonds. Reverse/repeated entries are
deduplicated; bond order, angles, dihedrals and backbone bonds are not inferred.
References to omitted alternate sites are skipped; unknown serials fail.
Supply native coefficients explicitly, for example
`{"style":"typed_bonds","topology":"system","coefficients":[[1,2,1]]}`.
LAMMPS coefficient conversion is unavailable because these files contain
no such coefficient sections.

## Persistence and validation

Coordinates, masses, types, charges, cell and selected topology are expanded
before saving protocols/checkpoints. Continuation needs no coordinate file.
[Benchmark](../benchmarks/results/coordinate-import/README.md) checks exact
imported states, 28 matched LAMMPS frames and four exact continuations with
coordinate files unavailable. Tests additionally cover alternate sites,
models, charges, crystal geometry, SCALE, invalid records/mappings and
continuation after deleting JSON and coordinate inputs.

Format references: [wwPDB coordinate records](https://www.wwpdb.org/documentation/file-format-content/format33/sect9.html),
[CRYST1/SCALE](https://www.wwpdb.org/documentation/file-format-content/format33/sect8.html),
[CONECT](https://www.wwpdb.org/documentation/file-format-content/format33/sect10.html),
and [Open Babel XYZ](https://openbabel.org/docs/FileFormats/XYZ_cartesian_coordinates_format.html).

[PDB coordinate export](pdb-export.md) writes checked fixed-column ensembles,
explicit residue/connectivity metadata and optional integer formal charges.
Its coordinate and cell precision limits apply on reimport.

[GRO input/output](gro.md) also exchanges center velocities and restricted
triclinic cells, using explicit mass_by_name/type_by_name and native unit
scales. Five-column atom labels are metadata; native owners follow rows.

[AtomEye CFG export](cfg-export.md) writes a separate snapshot per file,
including scaled coordinates and optional owner fields. The CLI accepts
--dump-format cfg with a quoted filename wildcard and optional --dump-elements.

[Extended CFG import](cfg-import.md) accepts read_cfg or system format cfg
with explicit periodicity and optional source-unwrapped display recovery.
Physical fields are resolved before saving protocols and checkpoints.

[YAML trajectory export](yaml-export.md) supports --dump-format yaml for
structured native physical snapshots, box/boundary metadata and optional
thermo observations, including duplicate protocol boundary frames.

[YAML trajectory import](yaml-import.md) provides read_yaml/iter_yaml and
system format yaml, with frame selection, explicit missing masses and
resolved physical inputs for complete native checkpoint continuation.
