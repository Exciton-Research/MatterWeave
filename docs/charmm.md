# Native CHARMM molecular terms

The original energy-switched CHARMM model used by LAMMPS's solvated peptide
example now runs inside MatterWeave. It includes ordinary/1-4 LJ parameters,
Urey-Bradley angles, weighted 1-4 LJ/Coulomb terms and typed impropers,
combined with harmonic bonds and Ewald/PPPM electrostatics.

This implements the older `lj/charmm/coul/long` energy switch. The newer
[CHARMM force-switch models](charmm-force-switch.md) are available separately,
with their conservative energy convention documented. Automatic force-field
assignment is not implemented. [CMAP corrections](cmap.md) and
[explicit Drude polarization](drude-thole.md) are available separately.
[Switched and implicit CHARMM charges](charmm-coulomb.md) provide the
finite-range electrostatic kernels and implicit 1-4 energy convention.

## Coefficients

| Class / run-file style | Parameters and convention |
| --- | --- |
| `CharmmLennardJones` / `charmm_lj` | Rows `[type_i,type_j,epsilon,sigma,epsilon14,sigma14]`; global `inner`, `cutoff`, `skin`, optional `special_bonds`; arithmetic mixing by default. |
| `UreyBradleyAngles` / `urey_bradley_angles` | Typed rows `[i,j,k,type]`; coefficients `[type,K,theta0,Kub,rub]`. Energy `K/2*(theta-theta0)^2 + Kub/2*(r13-rub)^2`, radians. Either stiffness may be zero. |
| `CharmmDihedrals` / `charmm_dihedrals` | Typed rows `[i,j,k,l,type]`; coefficients `[type,K,n,phase,weight]`. Torsion energy `K*(1+cos(n*phi-phase))`, integer `n >= 0`, radians. `pair_coefficients` uses CHARMM LJ rows and `mix` defaults to arithmetic. |
| `TypedImpropers` / `typed_impropers` | Typed rows `[i,j,k,l,type]`; coefficients `[type,K,chi0]`. Unsigned plane-angle energy `K/2*(chi-chi0)^2`, radians. |

The LJ switch is
`S(r)=(rc^2-r^2)^2*(rc^2+2*r^2-3*ri^2)/(rc^2-ri^2)^3`
between the inner and outer cutoffs. Forces include its derivative. Energy
and force vanish continuously at the outer cutoff. Epsilon may be zero;
sigma must be positive. Supply diagonal coefficients, and specify unlike
pairs or mix them. Ordinary and 1-4 parameters mix separately.

CHARMM dihedrals add explicit weighted bare 1-4 LJ/Coulomb interactions,
using epsilon14/sigma14 without a cutoff or switch. The Coulomb conversion
constant is one; `dielectric` divides that contribution. Empty
`pair_coefficients` means no LJ14. Multiple types may act on the same quartet;
repeating the exact quartet/type is rejected. Distances use connected
molecular coordinates reconstructed from minimum-image bond vectors.

Ordinary pair/electrostatic 1-4 weights must be zero when explicit CHARMM
1-4 terms are enabled, or they will be counted twice. Dihedral weights
separately account for repeated ring paths or multiple torsion entries.

## Import

Use `system.file` as described in [system import](system-import.md), with:

```json
"potentials": [
  {"style":"charmm_lj", "lammps_coefficients":"lj/charmm", "inner":8, "cutoff":10},
  {"style":"typed_bonds", "topology":"system", "lammps_coefficients":"harmonic"},
  {"style":"urey_bradley_angles", "topology":"system", "lammps_coefficients":"charmm"},
  {"style":"charmm_dihedrals", "topology":"system", "lammps_coefficients":"charmm"},
  {"style":"typed_impropers", "topology":"system", "lammps_coefficients":"harmonic"},
  {"style":"pppm", "cutoff":10, "alpha":0.4, "mesh":[96,96,96], "order":8}
],
"special_bonds": {"lj":[0,0,0], "coul":[0,0,0], "bonds":"system"}
```

Import converts harmonic stiffnesses and angles to native conventions,
retains dihedral weights, and imports the 1-4 pair coefficients into the
dihedral model. Two-value pair rows reuse ordinary epsilon/sigma for 1-4.
Override mixing consistently in both CHARMM classes. Expanded coefficients
survive restart without the original file. Real-unit data requires explicit
[unit conversion](system-import.md#units). A data file does not specify
constraints or the original integration script.

## Validation and numerical differences

Native harmonic impropers retain the energy gradient near planar equilibrium.
LAMMPS's legacy implementation clips small sine denominators to 0.001,
changing its force there. Tests check the derivative on both sides of the
plane and at equilibrium. Singular gradients away from equilibrium raise
an error, following existing native conventions.

The peptide benchmark imports 2004 atoms, 1365 bonds, 786 angles, 207
dihedrals and 12 impropers. LAMMPS reads the unchanged source in real units.
Both sides run short flexible NVE dynamics without SHAKE/RATTLE. Raw errors
are retained. Separate same-coordinate checks diagnose reference erfc,
Gaussian-constant and improper-clipping effects. Native restart must be exact.
[Saved measurements](../benchmarks/results/constraints-and-charmm/README.md)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charmm_peptide --lmp /path/to/lmp \
  --data /path/to/lammps/examples/peptide/data.peptide --out peptide
matterweave --input peptide/native-peptide.json --backend numpy \
  --steps 100 --temperature --pressure --checkpoint peptide.npz
```

Generated JSON embeds converted state/coefficients and a 0.1 fs equivalent
timestep. This validates implementation, not equilibrium properties.

Both manuals and source were checked at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[`pair_charmm`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_charmm.rst),
[`angle_charmm`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_charmm.rst),
[`dihedral_charmm`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_charmm.rst),
[`improper_harmonic`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_harmonic.rst),
`src/KSPACE/pair_lj_charmm_coul_long.cpp`, `src/MOLECULE/angle_charmm.cpp`,
`src/MOLECULE/dihedral_charmm.cpp` and `src/MOLECULE/improper_harmonic.cpp`.
