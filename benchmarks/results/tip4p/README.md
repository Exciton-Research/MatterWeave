# Implicit TIP4P charge sites and electric fields

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE,
KSPACE, RIGID and EXTRA-FIX packages:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.tip4p --lmp /path/to/lmp --out /tmp/tip4p-results
```

[Results](results.json) retain 25 unchanged source controls, 313 source
frames and 66 exact continuations. Each source directory includes a
portable `in.run`, complete molecular data and atom dumps. Dynamics
directories also contain thermodynamic JSON and a native checkpoint.
Copied source directories run independently. No source files are changed.
The synthetic reduced-unit coefficients validate numerical conventions;
they are not a physical water parameterization.

## Matched trajectories

Two waters and two ions exercise pure charges, physical-site LJ,
uniform M-site electric loading, flexible NVE/NVT/NPT and rigid NVE/NVT.
Mesh controls include analytic/ik differentiation and tilted-cell ik.
Source RATTLE is defined after both field and integration fixes, as its
manual requires.

| Observable | Flexible cut maximum | Flexible mesh raw maximum |
| --- | ---: | ---: |
| Position | 5.33e-15 | 7.94e-12 |
| Velocity | 5.83e-16 | 6.17e-9 |
| Force | 6.31e-13 | 6.90e-6 |
| Potential energy | 1.82e-15 | 9.99e-8 |
| Kinetic energy | 5.56e-17 | 1.69e-10 |
| Pressure component | 3.19e-16 | 3.58e-11 |
| Cell vector | 0 | 1.27e-12 |

Raw mesh differences are expected from the existing native PPPM
conventions. LAMMPS uses a five-coefficient real-space `erfc`
approximation and an approximate analytic mesh self-force subtraction.
Native uses the library `erfc` and retains the conservative mesh-energy
derivative. The benchmark independently calculates both known source
corrections and projects them from M onto O/H. It retains raw metrics
alongside these comparisons; it does not claim raw mesh force equality.

At the same source coordinates, accounting for `erfc` gives cut-force
agreement within `1.13e-14` and analytic mesh energies within `1.56e-15`.
Also accounting for the independently computed mesh self-force term gives
analytic mesh forces within `1.27e-14`. The ik comparison differs within
`1.42e-11` in force and `1.52e-11` in energy, from the mesh influence
function conventions described in the [mesh documentation](../../../docs/mesh-electrostatics.md).

Rigid source trajectories differ within `5.53e-9` in velocity and
`3.87e-12` in position. Source atom forces include discrete constraint
impulses and are not compared directly to native conservative forces.
The largest pressure difference is `1.74e-9`: native reports continuous
holonomic reactions, while source RATTLE reports the finite-step impulse
virial. Raw and corrected energy comparisons remain recorded.

## Independent work, images and continuation

An independently constructed molecular dipole gives uniform-field
energy and forces exactly and torque within `1.74e-17`. Separate unit
tests check Cartesian gradients, all nine affine derivatives, complete
nonsymmetric field virials, arbitrary IDs/order, OPC geometry, molecular
image shifts and deleted-file protocol restart.

One three-particle primitive water with complete Coulomb images is
compared against 64 explicit source waters (192 particles). Per-cell
energy differs within `3.11e-15`, atomic force within `8.33e-17` and
pressure within `3.23e-16`. Image exclusions remove only the written
water's intramolecular interactions.

All 24 source dynamics controls continue exactly. Another 42 native
controls cover cut/mesh charges, point/sphere/ellipsoid centers and
NVE/NVT/Langevin baths, with NPT for flexible waters. Conserved-energy
refinement ratios range from `3.99993` to `4.14057` under timestep
halving, including rigid and flexible cut/mesh models. The finest
drifts are about `1.5e-12` to `3.3e-12`; rigid tolerances limit the
last refinement's precision.

[Feature equations, units, source references and input](../../../docs/tip4p.md).
