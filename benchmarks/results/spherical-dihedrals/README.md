# Spherical dihedral validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE and
EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.spherical_dihedrals --lmp /path/to/lmp --out /tmp/spherical-results
```

[Results](results.json) retain 46 matched controls, 190 source frames and
60 exact native continuations. Each case retains portable data/decks,
dumps, raw thermo JSON and independent virial corrections. Dynamic cases
retain midpoint checkpoints. Three additional source decks audit a
collinear smooth limit.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 2.67e-15 |
| Force | 4.89e-15 |
| Potential energy | 1.45e-15 |
| Pressure after virial correction | 3.04e-18 |

Source gives its virial tally the wrong sign for the first bond vector.
Pressure comparisons add `2*(xi-xj) outer F_i / volume`, reconstructed
using raw source forces and coordinates. Raw pressure differences reach
`.002315`. Source energy, force and trajectories are not corrected.

Four profiles cover multi-term real-frequency coupling, smooth sine
weights, mixed bending/torsion and fractional torsion. Controls include
NVE/NVT/NPT, torsion and bend scans, reversed asymmetric roles, winding,
pure bending and constants. Forty-eight native point/sphere/body ensembles
include Langevin and continue bitwise. NVE energy drift ratios approach
four for every profile.

Sixty-four independent analytic energy/angular-work checks cover all three
generalized forces; maximum error is `3.89e-16`. Unit tests additionally
cover Cartesian/all-nine affine derivatives, momentum, smooth one/two-plane
collinear limits, constant/vanishing terms, branch cusps, large phases,
source conversion and deleted-input protocols.

The collinear audit gives zero raw source force versus native
`.699867003744993`. Native energy differentiation gives
`.6998670037145844`, error `3.04e-11`; unchanged source neighboring energies
also have a nonzero gradient. Native retains the analytic vector limit.
See [equations and domain conventions](../../../docs/spherical-dihedrals.md).
