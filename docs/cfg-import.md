# Extended CFG coordinate import

read_cfg imports one extended AtomEye CFG snapshot. Run files accept
system format cfg. Per-owner masses come from CFG mass/element blocks;
no chemical mass, force field, bond, charge or periodic boundary is inferred.

```python
from matterweave import read_cfg

system = read_cfg('snapshot.cfg', periodic=(True,True,True))
state = system.state
```

```json
"system":{"file":"snapshot.cfg", "format":"cfg",
          "periodic":[true,true,true], "unwrap":false}
```

The reader accepts the source dump cfg layout and repeated or grouped
mass/element blocks. It requires the extended .NO_VELOCITY. form with named
numeric auxiliary columns. All nine H0 entries must define restricted
lower-triangular cell vectors. General cell orientation, CFG strain/transform
headers, conventional unnamed velocity records and string auxiliary values
require conversion before import. Comments beginning with # and blank lines
are allowed. Atom count, row widths, finite values, positive masses and
complete headers are checked; extra or truncated records are rejected.

## Cell geometry and the source display expansion

Normally the basic length A scales H0 into the physical cell and fractional
coordinates multiply that cell directly. length_scale supplies an additional
explicit coordinate scale; its default is one. Directions default to open
because CFG contains no native periodic mask. Supply periodic explicitly
for repeating cells. Wrapped CFG coordinates do not recover missing image
flags or original unwrapped trajectories.

Source xsu/ysu/zsu uses A=10 to enlarge the AtomEye display, rather than the
simulation box. To recover that convention, choose unwrap=True explicitly:

    H_native = H0 * length_scale
    s_native = 10*s_CFG - 4.5

This option requires A=10. The reader never guesses whether A=10 denotes a
real basic length or the source display expansion. Without unwrap=True,
A=10 imports the displayed expanded cell. Native and source wrapped output
normally uses A=1. See [CFG export](cfg-export.md) for both display modes.

## Identity, physical fields and reference properties

An auxiliary id supplies positive, distinct 64-bit IDs; otherwise IDs follow
one-based file rows. State owners and metadata are sorted by imported ID.
An auxiliary type supplies native positive integer types. Otherwise types
follow sorted element labels, or explicit type_by_element rows. An explicit
mapping and embedded types cannot both be selected. Source's default C
rendering placeholder does not identify a chemical species or distinguish
source types; export a numeric type auxiliary when that distinction matters.

Complete vx/vy/vz restores center velocities; otherwise they start at zero.
q restores charges, otherwise zero. radius and optional complete
omegax/omegay/omegaz restore finite spheres. Complete shapex/shapey/shapez
and quatw/quati/quatj/quatk restore ellipsoids, with half full shape lengths
used as semiaxes. Optional complete angmomx/angmomy/angmomz restores angular
momentum; otherwise it starts at zero. qvelocity restores native charge
velocity. Partial physical component groups and incompatible geometries
fail explicitly. length_scale also scales radii and shape lengths. Other
auxiliary quantities retain file units; no time, charge or mass conversion
is inferred from the CFG Angstrom label.

CFGData extends CoordinateData with immutable properties, basic_length and
source_unwrapped. Every auxiliary, including unknown numeric columns, is
retained in sorted owner order. Stored forces, torques, auxiliary mass and
other observations are reference data. Forces and torques for dynamics are
computed by the selected potential. The physical mass comes from the CFG
mass block, including source's fixed-six-decimal printing precision.

run_fields() expands the imported coordinates, masses, cell, velocities,
charges and finite geometry into native inputs. Empty topology is retained;
no connectivity is inferred. Protocols and checkpoints embed the resolved
physical fields, so the CFG and run-file inputs can be removed before
continuation. Top-level run-file fields can explicitly override imported
physical fields using the normal system-import rules.

max_atoms, max_values, max_columns and max_bytes bound owners, numeric values,
row width and complete ASCII input. Defaults are one million, ten million,
1024 and 128 MiB. The reader accepts one configuration; wildcard sequence
selection is left to the caller.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[dump_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
[dump_cfg.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_cfg.cpp), and
[dump_custom.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp). The reader imports that emitted
format; it is not a claim that source read_dump itself supports CFG.
The output's six-decimal masses and default cell precision limit information
available on import. Native [CFG export](cfg-export.md) writes 17 digits.

The [benchmark](../benchmarks/cfg_import.py) recreates matched source/native
CFG trajectories through the completed implementations and independently
checks imported geometry with 100-digit cell products. Point/body inputs
exercise stored reference forces, translated display recovery and complete
physical continuation. Deleted CFG/run inputs and duplicate-boundary
protocols verify that restart depends only on saved native state.
[Archived controls](../benchmarks/results/cfg-import/README.md) record source
precision, observed errors and exact continuation counts.
