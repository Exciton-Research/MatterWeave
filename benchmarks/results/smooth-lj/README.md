# Smoothed Lennard-Jones validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.smooth_lj --lmp /path/to/lmp --out /tmp/smooth-lj-results
```

[Results](results.json) retain 112 source controls, 472 source frames and 42
exact native continuations. Source directories contain portable input decks,
data and dumps; dynamic cases also retain thermo JSON and midpoint native
checkpoints. No source code is changed.

Thirty dynamic cases cover uniform and typed pairs, geometric/arithmetic/
sixth-power mixing, explicit cross coefficients, fractional molecular weights,
raw/shifted energy, NVE/NVT/NPT and crossings in both directions. Eighty
static cases cover attractive, repulsive, sharp-cutoff, narrow-switch and
zero-inner-energy profiles, at both joins and the nearest representable
interior cutoff. Two primitive-cell controls compare self-images with 125
source particles. Twelve further native controls cover point/sphere/body
dynamics under NVE/NVT/NPT/Langevin.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.11e-15 |
| Velocity | 5.56e-17 |
| Force | 6.83e-13 |
| Energy | 6.40e-14 |
| Kinetic energy | 1.31e-17 |
| Pressure component | 3.34e-16 |
| Cell vector | 0 |

Fifty-six independent 100-digit integrals evaluate source cubic coefficients
about the inner join, independently of the native endpoint formulas.
They include nearest representable inner/cutoff distances and a switch
width near `1e-6`. The smooth cutoff retains cubic energy and quadratic
force roots: one native pair has energy `1.87e-47`, force `1.26e-31`, where
the source rounds to zero energy and force `2.22e-16`.

Native NVE refinement ratios are `3.9998443` and `3.9999386`. All 30 source
trajectories and 12 native ensembles continue exactly. Tests additionally
check all Cartesian/nine affine derivatives, self-image pressure work,
equal-cutoff sharp LJ and the native force-shift extension, source global
fallback cutoffs, both JSON forms and deleted-input protocol continuation.
[Model and numerical conventions](../../../docs/smooth-lj.md).
