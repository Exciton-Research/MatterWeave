# Primitive neural image validation

Reproduce from MatterWeave with NumPy, n2p2 v2.2.0 source models and a
serial LAMMPS executable containing ML-HDNNP linked to n2p2 v2.2.0:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/neural_images.py --lmp /path/to/lmp \
  --n2p2 /path/to/n2p2-2.2.0 --out /tmp/neural-images
```

Reference: LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with the n2p2 source archive
SHA256 `4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef`.
[results.json](results.json) records Python/NumPy versions, all controls,
independent results and published model hashes. Each source directory
contains a portable input using its own unchanged `model` folder, physical
data, dump, thermo values and a checkpoint from the matched trajectory.

The 41 controls and 205 frames cover all eleven pinned n2p2 descriptor
families: resolved-species 2/3/9/20/21/22 and atomic-number-weighted
12/13/23/24/25. Synthetic controls isolate nine global cutoff functions
and nine compact subtypes, include explicit units, scaling, aliases and
NULL overlaps, and exercise triclinic/slab/wire cells and NVE/NVT/NPT.
Two additional controls use unchanged published H2O RPBE-D3 and Cu2S PBE
models. Source aliases are canonically merged into physical species while
retaining particles, masses and coordinates. Pressure controls use full
3N temperature and selected-axis MTK-off pressure at a fixed origin.

| Quantity | Maximum absolute source difference |
| --- | ---: |
| Position | 8.89e-16 |
| Velocity | 6.94e-18 |
| Force | 3.51e-13 |
| Potential energy | 7.55e-14 |
| Pressure tensor | 5.95e-15 |

A separate six-neighbor analytic star gives energy and diagonal cell work
within `4.45e-16`, with exactly zero translation force. Five replicated
108-particle controls agree within `2.07e-15`. Three timestep refinements
give energy-drift factors `3.999980..4.000079`.
All 41 source-control and 36 additional point/sphere/body
NVE/NVT/NPT/Langevin checkpoint continuations are exact.
The 19 pre-change nearest-image controls in
[legacy-baseline.json](legacy-baseline.json) retain identical energies,
forces and cell work. Synthetic source files are retained both in each
control and in `synthetic-models` for direct reproduction.

These numerical controls do not assess physical transferability or
predictive accuracy of the primitive test geometries. See
[image counting, diagnostic methods and source conventions](../../../docs/neural-images.md).
