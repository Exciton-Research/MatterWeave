# CHARMM force switching and shifted Coulomb forces

`CharmmForceSwitch` / `charmm_force_switch` implements the LJ force
switch used by the pinned LAMMPS CHARMMFSW source. Its potential energy
integrates that force and vanishes at the outer cutoff. The
[complete example](../examples/charmm-force-switch.json) combines it with
shifted Coulomb forces, weighted proper torsions and independent molecular
exclusions. [Older CHARMM terms](charmm.md) remain available separately.

```python
from matterweave import CharmmForceSwitch, CoulombShiftedForce

lj = CharmmForceSwitch(
    ((1,1,.4,.9,.2,.8), (2,2,.3,1.1,.15,.95)),
    inner=1.1, cutoff=2.5, mix="arithmetic",
)
coulomb = CoulombShiftedForce(cutoff=3.)
```

LJ coefficient rows contain `type_i,type_j,epsilon,sigma,epsilon14,sigma14`,
as for `CharmmLennardJones`. Ordinary and 1-4 parameters mix independently.
`mix` selects arithmetic, geometric or sixth-power mixing. Inner and outer
cutoffs are positive with `inner < cutoff`. The force law supports
scalar/NumPy frames, molecular weights, complete cell virials and
`PeriodicImages`, including self images and image-resolved exclusions.
This implementation uses the scalar force evaluation path.

## Conservative force-switch energy

Between the cutoffs, the source's LJ force is multiplied by

```text
S(r) = (ro**2-r**2)**2 * (ro**2+2*r**2-3*ri**2)
       / (ro**2-ri**2)**3
F(r) = F_LJ(r)*S(r)
```

Below `ri` the force is ordinary LJ, and at/above `ro` it is zero.
Native energy is the integral `E(r)=integral_r^ro F(s) ds`. Below the
inner cutoff it is bare LJ plus the matching constant. The exact integral
contains powers and a logarithm; a small-distance-to-cutoff series avoids
cancellation near the edge and in narrow switching intervals. Energy
vanishes cubically at a generic outer edge and its derivative supplies
the stated force. The potential and its first two derivatives join
continuously at both cutoffs.

The pinned source reports a different LJ energy expression. Its derivative
differs from its reported force inside the switching interval. For
`epsilon=.4`, `sigma=1.2`, `ri=2`, `ro=3`, `r=2.3`, the unmodified source
force is `-0.0674353553084`; differentiating its reported energy gives
`-0.0627591434621`. Native evaluation retains the former force and reports
its conservative integral. Its energy therefore differs from raw LAMMPS
`pe`. The [archived audit](../benchmarks/results/charmm-force-switch/README.md)
preserves the three source decks and the measured difference.

Source comparison uses independent Gauss-Legendre integration to account
for that energy convention. It keeps raw energy differences as well.
No reference source is modified. The same source force-switch expression
appears in the short/long-range CPU implementations, their OpenMP/KOKKOS
variants, and the GPU kernels inspected for this feature.

## Shifted Coulomb and weighted 1-4 terms

`CoulombShiftedForce` / `coulomb_shifted_force` supplies the pair-only
electrostatic term in `lj/charmmfsw/coul/charmmfsh`:

```text
E = qi*qj/dielectric * (1/r + r/rc**2 - 2/rc)
F = qi*qj/dielectric * (1/r**2 - 1/rc**2)
```

Both vanish at the cutoff. There is no charge-square self energy.
Molecular/image Coulomb weights multiply the entire pair term. This is
distinct from native damped shifted-force Coulomb, whose DSF convention
includes its self term and bare molecular correction. For long-range
CHARMMFSW, combine the LJ model with ordinary Ewald/PPPM instead.

`CharmmForceSwitchDihedrals` / `charmm_force_switch_dihedrals` accepts the
same typed topology, torsion coefficients and `pair_coefficients` as
`CharmmDihedrals`, plus `inner`, `cutoff` and optional `coulomb_cutoff`.
It preserves the source's uncut, unswitched 1-4 LJ forces at all distances.
Its 1-4 LJ energy has the source constant
`4*epsilon14*(s**3-s**6)`, where `s=sigma14**2/(inner*cutoff)`.

Set `coulomb_cutoff` to the short-range Coulomb cutoff for CHARMMFSH
1-4 charges. `None` retains bare 1-4 Coulomb for Ewald/PPPM composition.
As in the source, the shifted 1-4 expression is uncut even when its
endpoint separation exceeds that cutoff. The source assumes ordinary
1-4 separations are short; the native model preserves its actual rule.

Use the same LJ switching cutoffs and pair/1-4 coefficients in the pair
and torsion models. Molecular 1-4 pair weights should be zero when explicit
torsion 1-4 weights supply those interactions. Different harmonic terms
on a quartet can share the appropriate 1-4 weight. Ordinary LJ and
Coulomb exclusions remain independent. Native torsion phases use radians;
data import converts source degrees.

The native Coulomb conversion constant is one. LAMMPS CHARMMFSW changes
the conversion in `real` units to `332.0716`, instead of the usual
LAMMPS `332.06371`. To reproduce those `real` energies with native
charges, multiply electron-unit charges by `sqrt(332.0716)` and apply
the [usual time/bath unit conversions](system-import.md). No conversion
or physical unit is inferred automatically from a molecular data file.

## Import, continuation and validation

Molecular import accepts `lammps_coefficients="lj/charmmfsw"` for the LJ
model and `"charmmfsw"` with `topology="system"` for the torsion model.
It includes diagonal/PairIJ 1-4 coefficients. JSON can also embed all
native coefficient rows. The model, exclusions and complete integration
state are saved; staged continuation does not need the original files.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charmm_force_switch --lmp /path/to/lmp \
  --out /tmp/charmm-force-switch-results
python3 -m unittest tests.test_charmm_force_switch -v
```

The [archived benchmark](../benchmarks/results/charmm-force-switch/README.md)
includes 36 dynamics controls, three source-energy probes, and 60 exact
checkpoint continuations. It checks both LJ boundaries, charged pairs,
three mixing rules, weighted torsions, long 1-4 separations, independent
exclusions and NVE/NVT/NPT with cut or long-range electrostatics.

An 80-digit independent force integral checks ordinary and narrow
switching intervals. All Cartesian and nine affine energy derivatives
are tested, as are vanishing-edge limits, primitive self images and
deleted-file staged import. Native energy refinement is second order.
Point/sphere/ellipsoid NVE, NVT, NPT and Langevin states continue exactly.

The source long-range real-space kernel uses a five-coefficient `erfc`
approximation; native Ewald uses the library function. The benchmark
records raw trajectory/force differences and independently subtracts the
known approximation when comparing the kernel. It retains both results,
separately from the LJ energy-convention correction.

## Manual and source references

Conventions use revision `06428256f980b63d014d81b9ad973a6141976a1b`:

- [CHARMM pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_charmm.rst)
  and [CHARMM dihedral manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_charmm.rst).
- `src/MOLECULE/pair_lj_charmmfsw_coul_charmmfsh.cpp`,
  `src/KSPACE/pair_lj_charmmfsw_coul_long.cpp` and
  `src/MOLECULE/dihedral_charmmfsw.cpp` for forces, energy offsets,
  long/short-range 1-4 rules and the CHARMM conversion constant.
- `src/ewald_const.h`, corresponding OpenMP/KOKKOS variants and
  `lib/gpu/lal_charmmfsw_fsh.cu` / `lal_charmmfsw_long.cu` for the
  inspected approximation and force-switch expressions.
