# Expanded LJ validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE,
EXTRA-PAIR and KSPACE for the combined-charge controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.expanded_lj --lmp /path/to/lmp \
  --out /tmp/expanded-lj-results
```

[Results](results.json) retain 61 source controls, 793 source frames and
84 exact continuations. Directories contain portable `in.run`, complete
particle/coefficient data and dumps; trajectories include thermodynamic
JSON and native midpoint checkpoints. No source code is changed.

Thirty-six typed trajectories cover three mixing rules, both source shift
modes, diagonal/explicit cross assignments, fractional weights and
NVE/NVT/NPT. Eighteen uniform controls cover signed/zero shifts. Three
more controls cross cutoff. A primitive cell is compared with 64 explicit
source particles, and three complete Coulomb-long trajectories use Ewald.

| Plain-pair observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Velocity | 1.39e-16 |
| Force | 4.92e-14 |
| Independently corrected potential energy | 1.34e-15 |
| Kinetic energy | 1.91e-17 |
| Pressure component | 5.82e-17 |
| Cell vector | 0 |

Plain source `lj/expand` uses a different energy offset than its
Coulomb-long sibling. Raw energy differences reach `.00641746815`.
Every active-pair correction is calculated independently from the two
cutoff LJ energies, including fractional weights. Corrected and raw
values remain in the results. Cutoff-crossing corrections drop from
`.0007635443637597345` to zero after the pair exits its cutoff.

Coulomb-long controls disable real-space table interpolation and use
alpha `.5`, cutoff `3.5`, and reciprocal bounds `10 10 10`. Raw force
differences reach `1.98e-8` from source's `erfc` polynomial, independently
predicted from its constants. At identical source coordinates, corrected
energy, force and virial agree within `7.22e-16`, `8.33e-16` and
`2.34e-15`. Native/source trajectory differences from the approximate
source force remain recorded, including velocity up to `8.39e-11`.

Nine independent force-work integrations use Simpson grids of
4,096/8,192/16,384 intervals; final differences are at most `2.00e-15`.
NVE refinement ratios range from `3.99804` to `4.00078`. All 60 source
trajectories and 24 additional native point/sphere/ellipsoid bath
controls continue exactly. Tests also verify all Cartesian/nine affine
derivatives, core domains, zero-expansion identity, translated exclusions,
cutoff fallbacks and deleted-file protocol continuation.

[Equations, cutoff geometry, source offsets and composition](../../../docs/expanded-lj.md).
