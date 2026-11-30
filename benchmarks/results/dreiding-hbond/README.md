# Dreiding hydrogen-bond validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026),
MOLECULE/EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dreiding_hbond --lmp /path/to/lmp \
  --out /tmp/dreiding-hbond-results
```

[Results](results.json) retain 80 matched source controls, 528 source
frames and 76 exact continuations. Folders contain portable `in.run`, full
molecular data, dumps and thermo JSON; dynamics folders retain native
midpoint checkpoints. Four additional angular-minimum source audits and
eight perturbed decks are recorded separately. No source code is changed.

All four LJ/Morse/angle-offset forms have ordinary/weighted NVE/NVT/NPT
controls. Static cases cover both switch boundaries, the outer cutoff,
multiple hydrogen types, reversed donor roles, odd powers, sharp cutoffs and wound
periodic triangles. Four additional NVE trajectories cross radial cutoff.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 7.11e-15 |
| Velocity | 8.68e-17 |
| Force in matched controls | 3.79e-14 |
| Energy | 2.28e-15 |
| Kinetic energy | 2.00e-17 |
| Independently corrected pressure | 6.94e-18 |
| Cell vector | 0 |

Source `ev_tally3` uses D-H and A-H arms for radial as well as angular
work. When D-A has a different minimum-image winding, the radial work
needs correction `(w-u+v)*F_D_radial/volume`. Raw pressure differences
reach `.003732583383`. Native affine derivatives and the independent
correction agree. Raw source pressure and correction tensors remain in
the results JSON; no force/energy corrections are applied to these cases.

Four separate angular-minimum audits expose the source `.001` sine floor.
At 140/165-degree offset minima, source hydrogen forces are about
`.00236604`/`.00256593`, despite vanishing energy derivatives. Native
forces agree with negative source energy differences within `4.45e-11`;
the eight independent equilibrium identities agree within `4.99e-15`.
These source force discrepancies remain explicit, separate from the table.

NVE refinement ratios range from `3.9999320` to `4.0000246`. All 28 source
trajectories and 48 native controls continue exactly. Native controls cover
point/sphere/oriented-body states under four baths, preserving rotations.
Tests additionally check all Cartesian/nine affine work, winding,
permutations, directed roles, singular collinear offsets and continuation
after deleting imported topology and run files in both JSON forms.

[Equations, source discrepancies and topology conventions](../../../docs/dreiding-hbond.md).
