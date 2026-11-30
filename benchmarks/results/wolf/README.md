# Wolf source forces and source-energy audit

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE
for the bonded exclusion controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.wolf --lmp /path/to/lmp --out /tmp/wolf-results
```

[Results](results.json) retain 36 dynamics controls, three source-energy
probes, one expanded-cell image control, 616 source frames and 48 exact
continuations. Each source directory has a portable `in.run`, complete
data and atom dumps. Dynamics directories include raw thermodynamic JSON,
independent energy-correction JSON and a native midpoint checkpoint.
Copied directories run independently; no source code is changed.

The pinned `coul/wolf` force subtracts its cutoff value, while its
reported energy omits the corresponding linear term. Native reports
the conservative force integral and retains the source's Wolf self term.
The three audit probes measure source force `-.167753385761` versus
negative source-energy derivative `-.188126917025` for charges `.7,-.4`,
separation `1.2`, alpha `.3` and cutoff `3`. Their difference
`.0203735312641` matches the analytic missing-force term within `1.64e-11`.

Controls cover alpha `0,.2,.7`, dielectric `1,2`, unweighted/fractional
molecular exclusions and NVE/NVT/NPT. Raw source energies are retained;
the maximum native/raw difference is `.105515143405`. Independent
closed source-energy calculations agree with raw source energies within
`2.23e-16`. The benchmark then adds the linear integral for the native
comparison.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.45e-15 |
| Velocity | 6.60e-17 |
| Force | 1.89e-15 |
| Corrected potential energy | 4.72e-16 |
| Kinetic energy | 1.83e-17 |
| Pressure component | 8.95e-19 |
| Cell vector | 0 |

The primitive image control compares one charge with 64 explicit source
charges, including the once-per-primary-charge self energy. Independent
Simpson quadrature of the source force plus analytic self energies
agrees within `2.44e-14` for nine damping/separation combinations.
Conservative energy refinement ratios are `3.9999929/3.9999938`.

All 36 source trajectories and 12 further point/sphere/ellipsoid bath
controls continue exactly. Tests additionally check all Cartesian and
nine affine derivatives, fractional bare corrections, self-image
exclusions, DSF/zero-damping identities, implicit TIP4P projection and
file-independent staged continuation.

[Equations, exclusions, self energy and source references](../../../docs/wolf.md).
