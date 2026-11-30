# REBO periodic image validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MANYBODY enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.rebo_images --lmp /path/to/lmp \
  --potential /path/to/lammps/potentials/CH.rebo \
  --out /tmp/rebo-image-results
```

[Results](results.json) retain 42 source controls, 258 source frames and
30 exact continuations. Source folders contain complete portable `in.run`,
`system.data`, `model.rebo`, dumps and thermo JSON. Dynamic folders also
contain a native midpoint checkpoint. No source code is changed.

Eight geometries cover triclinic diamond, flat/buckled graphene,
hydrogenated sheets, C/H chains, fractional one-carbon cells, one-hydrogen
chains and overlapping NULL mappings. Each has a primitive static/NVE/NVT
control and static explicit supercells with four and six repeats along
periodic directions. The fully periodic carbon/diamond cells add NPT.
Supercell energies/work are divided by cell count; forces are projected
onto each primitive owner. The largest source cell has 432 atoms.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.00e-15 |
| Velocity | 2.11e-14 |
| Owner force | 4.39e-13 |
| Energy per primary cell | 1.37e-12 |
| Kinetic energy per primary cell | 1.16e-18 |
| Native pressure component | 1.04e-11 |
| Cell vector | 4.45e-16 |

Raw source orbit force spread reaches `1.34e-11` in the fractional
one-carbon supercell. Source coordination polynomials use absolute
coordinates; the native implementation evaluates the equivalent local
Hermite patches. The raw differences remain recorded without corrections.
The native one-owner translation force is exactly zero while its image
stress remains finite.

Six independent C-C/C-H/H-H isolated-dimer formulas agree within
`7.11e-15`. An independent affine force-work integral across a
coordination-spline knot agrees within `1.00e-15`. Adaptive Gauss quadrature
uses 792 evaluations to resolve the change of spline patch; a single
unsplit 16-point rule is insufficient. NVE refinement ratios are
`4.0000302` and `4.0000077`.

All 18 dynamic source controls continue exactly. Twelve additional native
controls cover point, sphere and oriented-body states under NVE/NVT/NPT
and Langevin baths, preserving spins and orientations. Tests additionally
check all Cartesian/nine affine derivatives, direct native supercell
projection, winding, permutation, limits and deleted-file staged protocols.

Source metal-unit conversion uses `1.0364269e-4` native mass per amu,
`8.617343e-5` eV/K, and `1.6021765e6` bar per native pressure unit.
The copied coefficient SHA-256 is
`70b77656397c0468631af41883d3b781f30432189f749eb0c3d724141055cbd4`.

[Image counting, domains and units](../../../docs/rebo-images.md).
