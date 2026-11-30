# General triclinic LAMMPS data files

`read_lammps_data` accepts the source `avec`, `bvec`, `cvec` and
`abc origin` header rows. They select a general triclinic cell, converted
to the canonical restricted representation used by native simulation.
The same fields work through the ordinary run-file
`system.format="lammps_data"` interface; no conversion flag is needed.
[Complete mixed-body example](../examples/general-data.json).

Each vector or origin row contains three finite values followed by its
keyword. As in the source, any one general header selects this format;
omitted vectors default to the unit Cartesian axes, and omitted origin
defaults to zero. General headers cannot be combined with restricted
lo/hi bounds or tilt headers. Vectors must be independent and right-handed.
Duplicate headers, invalid row lengths and degenerate cells are rejected.

The [canonical rotation](general-dump.md) places A along positive x, B in
positive-y xy, and C at positive z. The returned `LammpsData` exposes the
written `origin` and proper `source_to_native` rotation R. For Cartesian
positions, `x_native=R*(x_written-origin)`. Integer image flags add complete
canonical lattice translations. Open directions reject nonzero image flags.
Boundary flags and units remain caller-supplied data-file settings.

All eight native atom styles are supported: `atomic`, `charge`,
`molecular`, `full`, `bond`, `angle`, `sphere` and `ellipsoid`.
Types, charges, molecule IDs, masses, typed topology and scalar coefficient
rows retain their existing meanings. General-frame velocity, angular
velocity and angular momentum are rotated by R. Body semiaxes remain
body-axis lengths. Ellipsoid body-to-space quaternions are multiplied on
the left by R's quaternion and normalized through the ordinary State API.
This differs from source custom dumps' computed quaternion columns:
data-file quaternions are written in the general Cartesian frame.
There is no orientation-frame switch for source data files.

Mixed flag-zero points and flag-one bodies retain the existing
[density/mass and spin rules](mixed-aspheres.md). Points have identity
orientation placeholders and no spin. Positive-radius sphere data retains
its per-particle density/radius convention. Explicit mass overrides and
force-field selection continue to work. Canonical native state is embedded
before protocols/checkpoints, so input-independent continuation does not
need the original general file or repeat its rotation.

The [benchmark](../benchmarks/general_data.py) compares 20 controls against
unchanged source `read_data` followed by restricted `write_data` output.
It covers all eight styles, mixed point/body flags, molecular topology,
explicit images, two nontrivial rotations and source header defaults.
The established restricted reader supplies an independent source state;
analytic rotated inputs also check positions. All 20 native continuations
are exact. [Measurements and reproduction](../benchmarks/results/general-data/README.md).
Unit tests additionally cover rejected mixed headers, invalid handedness,
default vectors and deletion of inputs during mixed-body protocols.
The reader requires only the standard library.

References consulted: local `doc/src/read_data.rst`, `write_data.rst`,
`src/read_data.cpp`, `domain.cpp`, `atom_vec.cpp`,
`atom_vec_ellipsoid.cpp` and `math_extra.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Coordinate, vector, quaternion
and default-header conventions match those source controls. Hybrid atom
styles and other unsupported data sections retain their existing limits.
