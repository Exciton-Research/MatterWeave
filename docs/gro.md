# GRO coordinates and velocities

read_gro, iter_gro, GROWriter and write_gro exchange GROMACS GRO center
coordinates, optional center velocities and restricted triclinic boxes.
Masses and particle types are explicit native inputs:

```python
from matterweave import read_gro, write_gro

data = read_gro('water.gro',
                mass_by_name={'OW': 16., 'HW1': 1., 'HW2': 1.},
                length_scale=10., velocity_scale=10.,
                periodic=(True, True, True))
write_gro('copy.gro', [data], length_scale=10., velocity_scale=10.)
```

GRO numeric positions use nm and velocities use nm/ps. length_scale means
native length per nm; velocity_scale means native velocity per nm/ps.
Both default to one, treating native numerical values as those file units.
They must be finite and positive. Native force-field parameters and time
units remain the caller's responsibility. Masses are supplied in native
mass units; no force-field or unit-system inference occurs.

## Import and metadata

read_gro selects a zero-based frame; iter_gro streams concatenated records.
Each returns GROData, a LammpsData container with state, names, residues,
serials, comment and optional time. mass_by_name maps exact atom-name tokens
to positive masses. type_by_name optionally maps them to positive native
types; otherwise sorted distinct names receive sequential types. Several
names may explicitly share a type. No element is inferred from an atom name,
and no bonds, charges, body geometry or thermal bath are assigned.

Native owner IDs are row numbers 1 through N. Five-column file atom numbers
are retained in serials as descriptive labels, including zero and repeated
wrapped numbers. They never merge native owners. Residue metadata contains
(number, name) pairs. The full title remains comment; one whitespace-delimited
t= value is retained as file time. It does not set State.step, which starts
at zero. Run-file loading applies the usual native row indexing.

Absent velocities become zero. Three box values specify an orthogonal cell;
nine use the GRO vector-component ordering. The permitted tilted cell has
vectors (lx,0,0), (xy,ly,0), (xz,yz,lz). Nonzero unsupported vector components
require an explicit coordinate conversion. A zero box becomes cell=None
for open input and is rejected with periodic directions. GRO does not store
periodic flags; periodic defaults to three false values and must be supplied
explicitly when needed. Box origin is zero.

The reader accepts one through twelve coordinate decimals, detecting the
fixed field width from decimal-point spacing. Present velocities require
one additional decimal at the same width. Partial velocity triples, mixed
present/missing velocity rows, nonfinite values, malformed fields, unsupported
boxes and truncated records are rejected. Every earlier record traversed to
a selected frame is structurally validated, while mass/type coverage is
required only for the selected frame. Titles are printable ASCII of at most
1024 characters; LF and CRLF records are supported. max_atoms defaults to
one million and max_bytes to 128 MiB per frame. Both are configurable bounds.

## Export

GROWriter writes a new file exclusively after its first complete valid frame.
It accepts State, array Frame and LammpsData snapshots. Defaults are three
position decimals, four velocity decimals, included velocities and numeric
native-type names. type_names supplies explicit tokens of one through five
printable ASCII characters. Imported GROData preserves its names, residue
metadata, descriptive serials and title when overrides are omitted. Other
snapshots use residue (1, UNK). Explicit residues supplies one number/name
pair per owner. No chemistry is assigned by these defaults.

Serials normally follow row order modulo 100000. preserve_ids=True instead
requires native owner IDs to fit nonnegative five-column integers. Residue
numbers must also fit that range. Owner order, types, names, residue metadata
and serial labels remain fixed within a written trajectory; the cell may
change, including during NPT. Frame order and row identity remain explicit.

precision accepts one through twelve position decimals; velocity precision
is one higher and both field widths are precision+5. The default matches
ordinary GRO output. Variable precision is retained for interchange with
readers that support it; use the default when another tool requires standard
8-column fields. Every rounded field must fit. For default precision,
coordinates must round between -999.999 and 9999.999 file units, and velocities
between -99.9999 and 999.9999. The corresponding quantization bounds are half
the last output decimal times the selected native unit scale.

The box uses free-format full-precision numbers, with three components for
an orthogonal cell and nine for a tilted one. Positive cell lengths must
remain positive after unit conversion. Frame unit conversion rounds through
ordinary binary numbers; it does not assert exact original-coordinate
recovery after decimal quantization. An absent cell writes three zero values.

A default title records the native step. Explicit time is a file time in ps;
custom comment supplies the entire title instead. Conflicting explicit and
imported title times are rejected. GRO time is descriptive metadata, not an
integrator checkpoint clock. Closing is idempotent; an empty context or an
empty write_gro call fails. Invalid later frames retain the complete earlier
file prefix. Existing files are never overwritten.

## Run files, CLI and continuation

```json
{"system": {"file": "water.gro", "format": "gro", "frame": 0,
            "mass_by_name": [["OW",16], ["HW1",1], ["HW2",1]],
            "length_scale": 10, "velocity_scale": 10,
            "periodic": [true,true,true]}}
```

The ordinary run box, potentials and dynamics settings remain explicit.
See the [input](../examples/gro.json), [coordinate file](../examples/gro.gro)
and [runner](../examples/gro.py). --dump-format gro writes default-precision
center/velocity records. --dump-elements supplies names for types 1,2,...;
Python type_names also supports arbitrary five-character atom names. CLI
export uses unit scales of one; use Python for another conversion or precision.
A checkpoint accompanies the original full physical state independently.

GRO import starts a fresh point system with supplied masses and types.
Velocities and cell are represented; forces, charge, constraints, sphere/body
fields, contact memory, stochastic phase and ensemble variables are not.
Original finite-body or bath continuation uses a native checkpoint. A run
created from a GRO point import can itself be checkpointed and resumed exactly,
including a staged protocol after the original coordinate and JSON files are
deleted. No missing body or ensemble fields are reconstructed from GRO.

## References and validation

The format references are the [GROMACS GRO specification](https://manual.gromacs.org/current/reference-manual/file-formats.html#gro)
and [GROMACS coordinate I/O source](https://github.com/gromacs/gromacs/blob/main/src/gromacs/fileio/groio.cpp).
The native restrictions, row identity, mappings, bounds, unit scales and strict
validation described above are deliberate implementation choices.

[Reproducible evidence](../benchmarks/results/gro/README.md) converts unchanged
LAMMPS snapshots and checks literal fields against independent 100-digit
Decimal rounding. It checks quantization and independent Morse energies,
all four native geometry families across eight ensembles, changing cells,
original and fresh-import checkpoint tails, deleted-source protocols and
100001 distinct owners spanning wrapped five-column atom labels. These are
format and physical workflow checks; an external GROMACS executable is not
invoked and no arbitrary GROMACS topology compatibility is claimed.
