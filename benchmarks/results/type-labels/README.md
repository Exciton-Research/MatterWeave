# Named data-file type import

Completed with unchanged LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), serial
MOLECULE/ASPHERE, Python 3.14.4 and NumPy 2.5.5.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/type_labels.py --lmp /path/to/lmp --out /tmp/type-label-results
```

Eighteen reader controls cover two general triclinic bases and every
native atom style: atomic, charge, molecular, full, bond, angle, sphere,
ellipsoid and mixed point/ellipsoid flags. Label names include literal
hash, single/double quote, plus and bracket characters. The unchanged
source independently reads each named input and writes restricted data;
native import compares both representations, including masses, original
IDs, molecular topology, cell, images, spin and body orientations.
Analytic rotated coordinates provide a separate reference.

| Reader measurement | Maximum difference |
| --- | ---: |
| Analytic position | 1.78e-15 |
| Source canonical position | 1.78e-15 |
| Source canonical velocity | 8.68e-18 |
| Source canonical cell | 2.06e-15 |
| Mass | 0 |
| Spin | 1.67e-16 |
| Orientation matrix | 5.56e-16 |

Two moving four-atom molecular controls use orthogonal/triclinic cells,
all five type namespaces, named masses and topology, harmonic bonds,
angles and impropers, OPLS dihedrals and Coulomb molecular exclusions.
Across 26 unchanged-source frames, position/velocity/force/energy/pressure
differences are at most `1.78e-15`, `1.06e-16`, `1.20e-13`, `6.00e-15`
and `2.00e-16`. Independent direct harmonic spring energies agree exactly.

All 30 continuations are exact: 18 general-cell cases plus 12 molecular
runs spanning numeric versus named coefficient fields and NVE/NVT/NPT.
The named coefficient fields are an explicit native extension. The
pinned source resolves data atom, mass and topology labels but requires
numeric coefficient indices. Matched source inputs use those numeric
indices, and each molecular control separately archives the original
source reader's rejection of its named-coefficient input.

`results.json` contains individual measurements. All named inputs,
source decks, canonical source data, source trajectory dumps/thermo
rows, raw coefficient-label audits and 30 embedded checkpoints are
included. [Conventions and supported scope](../../../docs/type-labels.md).
