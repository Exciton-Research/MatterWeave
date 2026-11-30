# Region-selected kinetic validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.region_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/region-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source differences](../../../docs/region-kinetics.md).

[results.json](results.json) retains 317 matched controls and 778 source
frames, two separate audits, two independent checks and twelve exact
ensemble continuations. Largest scalar/vector/count error divided by
max(1,abs(native)) is 1.111e-16. Source spatially rescaled velocities match
native exactly. Raw data, decks, screens, source velocities and native
diagnostics are retained. Counted controls are identified in results.json;
an initial open-region membership probe is also retained separately.

Controls cover all seven primitive regions, Boolean volumes, moving
translation and rotation, groups, four particle shapes, two dimensions,
unwrapped primary selection and sixteen spatial rescaling cases. Moving
controls retain five successive static-coordinate frames to verify changes
in membership. Other controls retain two frames. Explicit zero/default
extra DOF are compared. Constraint inference is deliberately disabled,
following source temp/region's boundary convention.

Independent selected energy sums and target temperatures verify native
results and exact preservation of outside velocities. Twelve point,
sphere and body NVE/NVT/NPT/Langevin continuations explicitly use each saved
global step to reproduce moving membership, kinetic diagnostics and
rescaled snapshots. Snapshot rescaling does not change the trajectories
being used for these observations.

The range audit retains source scalar overflow while differently ordered
source tensor entries remain finite and match native exactly. The open
membership audit retains Region::match's openflag shortcut, which selects
every group owner. Native uses its established enclosed-volume convention.
Source all-owner scalar/vector/count prediction error is below 4.4e-19.
