# PDB export validation archive

Source revision: 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026).
[Format, precision, limits and import semantics](../../../docs/pdb-export.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.pdb_export \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 16 matched source-converter controls
and 48 exported configurations: four cell/boundary geometries, explicit
chemical or anonymous labels and sequential/preserved serial policies.
Each runs unchanged LAMMPS Morse dynamics and its unchanged dump2pdb.py
converter with an explicit literal ATOM template. Native HETATM fields
after the six-character record name match every source atom field exactly.
The legacy converter writes concatenated END-delimited snapshots; native
writes MODEL/ENDMDL ensembles and one final END. Neither its header layout
nor the external VMD molfile plugin is claimed as byte-compatible.

Source coordinate quantization is at most 0.0004054384403520128. Independent
closed Morse energies on the original source coordinates differ from native
by at most 0.0. Every exported coordinate independently
matches 100-digit Decimal rounding of the original binary floating value.
Twenty-four independent randomized literal checks also verify nonsequential
serials, signed formal charges, redundant/split connectivity and round trips.

Thirty-two native controls cover point/sphere/body/mixed shapes over NVE,
NVT, Langevin, isotropic/independent-axis/axis/triclinic/stress pressure
modes. Each writes nine separate snapshots, for 288 native configurations;
pressure cells are not squeezed into a fixed-cell ensemble. Their maximum
coordinate quantization is 6.010881611473451e-05. Every original physical
trajectory has an exact checkpoint continuation. Each case also imports
its initial PDB as a fresh point system, with explicitly supplied mass,
zero velocities and omitted partial charges, then evolves under a displaced
harmonic reference and checks exact continuation. These additional 32 fresh
point checkpoints do not claim recovery of original body or ensemble state.

Source decks, full-precision custom dumps, all auxiliary format controls,
converter templates/output/screens, native PDB snapshots and checkpoint
files remain in the archive. Setup attempts with an incomplete stress tuple
and unrenumbered imported owner IDs remain in sibling before-* archives;
they are not counted as successful controls. No parent source was modified.

Final regression validation: all 1958 tests pass from source (392.896 s)
and the independently installed wheel (390.142 s). The standard-library
run passes all 1958 tests with 563 array-dependent skips (68.030 s).
All 40 focused tests, 11 historical checkpoints, scoped style and global
whitespace checks pass. [CLI evidence](cli/verification.json) records
identical scalar/array/wheel bytes and exact step-13 continuation through 16.
