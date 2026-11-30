# Extended XYZ export validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [format and physical fields](../../../docs/extxyz-export.md).
Use an unused output directory because the writer preserves existing files:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.extxyz_export \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 32 source format controls and 96
compared frames: all eight velocity/force/mass switches over orthogonal,
tilted, partially periodic and open cells. The shared source deck also
writes an independent full-precision custom trace. Native export/import
retains those physical values exactly. Independently rounding each value
to six significant digits reproduces source extxyz positions, velocities
and forces exactly. Maximum source output rounding is 4.562e-6, separate
from native full-precision output. Direct analytic Morse forces/energies
and source energies agree within 2.221e-16 for the full-precision states.

The input cell supplies exact vectors. Reconstructing a triclinic length
from custom-dump bounding intervals can differ by an ulp; that intermediate
coordinate-reader rounding is not a writer error or an altered source cell.
The earlier control remains under before-known-source-cell. Source deck,
data, dumps and regenerated successful screens remain available. Each
reference-with-screen directory was checked to reproduce all original
source XYZ and custom dumps byte-for-byte. The shared source-import
benchmark's existing physics checks and checkpoints also run, but are not
counted twice here.

Thirty-seven native controls export 333 snapshots. These include all four
particle shapes over all eight ensembles, dynamic charges, constrained
NVE/NVT/Langevin and a body protocol with a changing timestep. Coordinates,
velocities, cell, mass, types, charge, radii/spin, body axes/quaternion/world
angular momentum, charge velocities and removed degrees of freedom are
checked exactly. Twelve additional independent literal snapshots cover
open/tilted/partial geometry and charge velocities for every shape. Unit
fixtures also check explicit ASCII rows, hand-rotated general-basis body
fields, valid-prefix behavior, limits and CLI cadence/boundary duplicates.

Thirty-six fresh imported runs match identical fresh starts exactly, then
continue from their own checkpoints exactly. A separate protocol checkpoint
continues after deleting its original body XYZ and JSON inputs; archived
copies retain their initial content. Coordinate files do not store ensemble
variables, model/topology definitions, force caches or contact history and
are not claimed to resume the original ensemble phase.

Earlier extra charge/protocol validations remain under
before-explicit-charge-fresh-check and before-constrained-controls. The
finished implementation's constrained, charge and protocol controls were
rerun after adding explicit fresh-start comparisons. All source input and
output files are retained. No parent LAMMPS source was modified.
