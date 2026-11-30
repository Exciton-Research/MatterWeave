# Complete primitive-cell covalent image environments

Completed with unchanged LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), serial
MANYBODY, Python 3.14.4 and NumPy 2.5.5.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/covalent_images.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/covalent-image-results
```

Eighty-three source controls compare 747 frames across synthetic single/
mixed SW, Tersoff, ZBL, MOD/MOD-C, both radial-shift signs, tilted primitive
cells, slabs, wires, element aliases and NULL overlaps. One-atom cells
also compare NVE/NVT/NPT against source image environments. Seven
unchanged published parameter files cover Si, Si/C and Ga/N components;
their hashes are retained in `results.json`. GaN MOD validates the
short-range component in isolation.

Source runs use metal units with explicit native mass, temperature and
pressure conversions, complete 3N temperature and selected-axis MTK-off
pressure control. Synthetic coefficients are explicit input records;
no fitted parameters are adjusted for agreement.

| Measurement over 747 matched frames | Maximum difference |
| --- | ---: |
| Positions | 6.67e-16 |
| Velocities | 2.78e-17 |
| Forces | 7.11e-14 |
| Potential energy | 1.91e-14 |
| Kinetic energy | 1.74e-18 |
| Pressure | 1.17e-15 |
| Cell vector | 8.89e-16 |

Independent one-atom cubic stars retain six face-neighbor images.
SW has 15 distinct angular neighbor pairs, with total squared-angle
factor `8/3`; each Tersoff directed bond has one opposite and four
perpendicular neighbors in its bond-order environment. Closed energy
and cell-work errors are at most `1.12e-16` for SW and `4.45e-16` for
Tersoff. Both have exactly zero atomic translation force and nonzero
cell work.

Twenty parent/shift variants are also compared with 27-fold replicated
minimum-image systems. Maximum energy/force/work differences are
`1.12e-15` / `4.43e-14` / `1.12e-13`. Four Hamiltonian refinements halve
dt from .004 to .002 to .001 over duration .04, with drift ratios
`3.9998339` through `4.0003730`.

All 203 continuations are exact: 83 source-matched runs and 120
point/sphere/ellipsoid NVE/NVT/NPT/Langevin runs. The captured pre-change
`legacy-baseline.json` retains 20 ordinary nearest-image controls with
exactly unchanged energies, forces and cell work. Unit tests additionally
check nine affine derivatives, partial/open replication, ignored-only
states, graph limits, unrelated-potential scope and deleted-file protocols.

Each source directory includes its exact coefficient file, input deck,
data file, trajectory dump, thermo rows and embedded restart. Synthetic
MOD records use explicit MOD/C zero/nonzero constants; published files
retain their original style and bytes. The archive contains all 203
checkpoints and full per-case measurements.
[Counting rules and supported scope](../../../docs/covalent-images.md).
