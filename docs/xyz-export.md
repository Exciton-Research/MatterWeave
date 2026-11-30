# Plain XYZ output and streaming input

XYZWriter and write_xyz write full-precision coordinate trajectories:

```python
from matterweave import XYZWriter

with XYZWriter('coordinates.xyz', type_labels={1: 'C', 2: 'H'}) as output:
    for frame in frames:
        output.write(frame)
```

Frames contain an atom count, a comment and label/x/y/z rows. Numeric
native types are the default, following source XYZ. type_labels supplies
explicit names; imported coordinate data retain available element symbols
unless a mapping is supplied. Labels are single printable ASCII tokens
up to 64 characters, and a supplied mapping must cover every exported type.
They are names, without chemical inference. Coordinates use 17 significant
digits and retain their supplied order and unwrapped values. Cells, images,
charges, masses, velocities, shape, spin, topology and model definitions are
not represented by the plain XYZ format.

The default comment follows source syntax, with the snapshot timestep.
An explicit time is appended when supplied; it is not inferred from dt.
A custom comment can replace this metadata. Comments must be single ASCII
lines of at most 1024 characters. Default limits are one million atoms and
128 MiB per frame. The atom count and cadence can vary; duplicate steps
are allowed. The writer creates a new file only after validating the first
frame. Existing files and valid prefixes survive failed writes. Empty
successful contexts and writing after close are errors.

Use [extended XYZ](extxyz-export.md) when the extra physical columns and
cell are needed. Exact ensemble continuation uses a checkpoint.

## Streaming chemical-symbol input

```python
from matterweave import Cell, iter_xyz

for data in iter_xyz('coordinates.xyz', mass_by_element=(('C', 12.), ('H', 1.)),
                     cell=Cell((8., 9., 10.))):
    print(data.state.positions, data.comment)
```

iter_xyz is the streaming counterpart of read_xyz. It retains the strict
chemical-symbol reader: labels require one or two letters, masses must be
provided explicitly and the optional cell comes from the caller. Numeric
or arbitrary custom source labels must be replaced with chemical symbols
before using that reader. Writer label support is broader to match source
XYZ and visualization tools. The writer's type_labels option can directly
produce chemical-symbol files for native import.

Each imported frame has sequential one-based IDs, zero velocity/charge,
no finite-particle orientation/spin and a fresh zero MD step. Comments are
retained verbatim without interpreting timestep, time or extended-XYZ
attributes. No bonds are inferred. Element/type mappings can be generators
and are captured once for the whole stream. read_xyz(frame=...) keeps its
existing behavior: mass mappings need cover only the selected frame.

## Command line

```sh
PYTHONPATH=. python3 -m matterweave --input examples/xyz_export.json \
  --backend numpy --dump coordinates.xyz --dump-format xyz --dump-every 3 \
  --dump-elements C H
```

The initial frame, absolute cadence and final completed frame are retained.
Protocol boundaries can emit two snapshots at the same step. --dump-elements
maps numeric types 1,2,... to explicit names and applies to xyz/extxyz.
XYZ accepts source-style custom names; extended XYZ's native reader uses
chemical symbols. Missing type coverage is an error before opening output.
The Python API supports arbitrary positive type keys. Without supplied
names, plain XYZ uses numeric types and extended XYZ uses X with separate
numeric type and mass columns.

The [input](../examples/xyz_export.json) and [runner](../examples/xyz_export.py)
use new output filenames. A coordinate import initializes fresh dynamics;
a checkpoint of that imported run embeds the completed physical phase and
remaining protocol independently of its original XYZ or JSON files.

## Source and independent checks

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[label/time controls](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst) and
[XYZ implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_xyz.cpp). Source default formatting
uses six significant digits; a user-selected 17-digit line format supplies
the independent full-precision comparison. Buffered and direct source
writes are both checked. Numeric types, explicit element names, arbitrary
labels and type-label maps use distinct source paths.

The [archive](../benchmarks/results/xyz-export/README.md) records source
format controls (128 cases, 512 configurations) and a closed free-flight
coordinate check. Native centers
from point/sphere/body/mixed trajectories span every supported ensemble.
Thirty-two native controls cover 288 center snapshots; a separate
deleted-input protocol checks completed-state checkpoint continuation.
Streaming imports are checked against the stored coordinates while keeping
the format's missing physical fields explicit. Source default rounding is
reported separately from native full precision. Native row order is kept;
source comparisons explicitly sort their reference rows by atom ID.
