# Radius-driven expanded LJ validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with
EXTRA-PAIR and ASPHERE for the sphere thermostat controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.sphere_expanded_lj --lmp /path/to/lmp \
  --out /tmp/sphere-expanded-lj-results
```

[Results](results.json) retain 47 source controls, 611 source frames and
58 exact continuations. Directories contain portable `in.run`, complete
sphere/coefficient data and dumps; dynamics directories include thermo
JSON and native midpoint checkpoints. No source code is changed.

Thirty-six typed trajectories cover three mixing rules, both source
shift modes, diagonal/explicit cross assignments and NVE/NVT/NPT. Six
uniform controls, three cutoff crossings and a tilted control also
continue exactly. A primitive cell is compared with 64 source particles.
Source spins start at zero; separate native bath controls use nonzero spins.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 7.98e-17 |
| Force | 1.99e-14 |
| Independently corrected energy | 1.28e-15 |
| Kinetic energy | 1.83e-17 |
| Pressure component | 1.02e-17 |
| Cell vector | 1.78e-15 |

Raw source energy offsets reach `.000772079785`. Independent corrections
use each active pair's actual radii and core cutoff. Crossing corrections
drop from `.0001483913404529298` to zero. The source sixth-power automatic
cross epsilon is zero because its mixing call supplies zero widths;
both this behavior and explicit nonzero cross rows are matched.

Nine independently integrated force-work values agree within `1.84e-16`.
Fixed-radius NVE refinement ratios range from `3.99989` to `3.99999`.
All 46 source trajectories and 12 additional native controls continue
exactly. Four native controls couple LJ with MDR under NVE/NVT/NPT and
rotational Langevin baths, retaining exact contact memory and changing
radii. The first radius grows from `.4` to at least `.40000223` in all
four controls; inactive overlap rows do not enlarge the LJ search bound.

Tests additionally check Cartesian/nine affine work, changing support,
particle permutations, fractional molecular weights, image exclusions,
core domains, coefficient fallbacks and deleted-file protocol continuation.

[Equations, source offsets, type mixing and radius conventions](../../../docs/sphere-expanded-lj.md).
