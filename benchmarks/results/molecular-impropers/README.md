# CVFF and inversion improper energies

Completed with unchanged LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), serial
MOLECULE/EXTRA-MOLECULE, Python 3.14.4 and NumPy 2.5.5.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/molecular_impropers.py --lmp /path/to/lmp --out /tmp/improper-results
```

One hundred controls compare 2100 matched trajectory frames. They cover
CVFF d=-1/+1 and every implemented multiplicity 0 through 6, umbrella
targets 0, .4, pi/2 and 2.4 radians, Fourier all=0/1 with nonzero or zero
C1, and three mixed-type models with distinct center orders. Each runs
in orthogonal, triclinic, partly periodic and open cells. Input/source
coefficients retain their stated factors; only umbrella angles convert
between written source degrees and native radians.

| Measurement over 2100 matched frames | Maximum difference |
| --- | ---: |
| Positions | 1.34e-15 |
| Velocities | 7.64e-17 |
| Forces | 4.84e-14 |
| Potential energy | 3.11e-15 |
| Pressure | 2.75e-17 |
| Independent direct angular energy | 1.12e-15 |

Three NVE refinements halve dt from .004 to .002 to .001 over duration
.08. Energy-drift ratios range from `3.9998348` to `4.0001199`. All 106
continuations are exact: 100 source-matched runs plus three NVT and three
NPT runs. Unit tests additionally verify analytic torques, nine affine
derivatives, smooth limits, rejected cusps, fixed-distance minimization
and imported protocols after deleting their original files.

The source umbrella/Fourier sine clamp is outside the matched trajectory
geometries. Three separate same-coordinate audits at
`omega=pi/2-1e-5` preserve the raw differences:

| Model | Raw energy difference | Raw maximum force difference |
| --- | ---: | ---: |
| Umbrella, zero target | 6.9300000e-4 | 9.8005693e-1 |
| Fourier, nonzero C1 | 2.7636008e-4 | 3.9202278e-1 |
| Fourier, C1 zero | 8.3991600e-7 | 3.39e-21 |

Native values agree with independent unclamped angular energies; the
source clamp is not absorbed into a force/energy tolerance. Even Fourier
terms retain the exact polynomial force limit while the source energy
is clamped. Undefined hemisphere boundaries and non-even perpendicular
cusps are explicitly rejected by native evaluation. The original source
CVFF implementation supports multiplicity 5, despite its manual omission.

The archive includes all source input decks, data files, force/coordinate
dumps, thermo rows, all 106 checkpoints, raw clamp audit JSON and full
per-case measurements. [Geometry and numerical conventions](../../../docs/molecular-impropers.md).
